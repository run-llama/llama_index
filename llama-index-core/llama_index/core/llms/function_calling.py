import asyncio
import json
from abc import abstractmethod
import functools
import inspect
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Iterator,
    List,
    Optional,
    Sequence,
    Type,
    Union,
)

from llama_index.core.base.llms.types import (
    ChatMessage,
    ChatResponse,
    ChatResponseAsyncGen,
    ChatResponseGen,
    ToolCallBlock,
)
from llama_index.core.llms.llm import LLM, ToolSelection

import logging

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from llama_index.core.chat_engine.types import AgentChatResponse
    from llama_index.core.tools.types import BaseTool


class IncompleteToolCallError(RuntimeError):
    """
    Raised when a model emits a tool call whose arguments are not complete JSON.

    Streaming tool calls arrive incrementally. A provider connection can close
    before the argument JSON is finished, and some integrations parse the
    partial JSON instead of rejecting it. Running such a tool call would silently
    replace the missing arguments with their defaults, so callers must stop
    before execution.
    """


def _tool_call_key(
    tool_call_id: Optional[str], tool_name: Optional[str], index: int
) -> str:
    """Build a stable key for a tool call across streaming chunks."""
    if tool_call_id:
        return f"id:{tool_call_id}"
    if tool_name:
        return f"name:{tool_name}:{index}"
    return f"index:{index}"


def _get_legacy_tool_call_fields(
    tool_call: Any,
) -> tuple[Optional[str], Optional[str], Any]:
    """Extract id, name, and raw arguments from legacy tool-call payloads."""
    if isinstance(tool_call, dict):
        call_id = tool_call.get("id") or tool_call.get("tool_id")
        function = tool_call.get("function")
        if isinstance(function, dict):
            return call_id, function.get("name"), function.get("arguments")
        if function is not None:
            return (
                call_id,
                getattr(function, "name", None),
                getattr(function, "arguments", None),
            )
        return (
            call_id,
            tool_call.get("tool_name") or tool_call.get("name"),
            tool_call.get("tool_kwargs", tool_call.get("arguments")),
        )

    call_id = getattr(tool_call, "id", None) or getattr(tool_call, "tool_id", None)
    function = getattr(tool_call, "function", None)
    if function is not None:
        return (
            call_id,
            getattr(function, "name", None),
            getattr(function, "arguments", None),
        )
    return (
        call_id,
        getattr(tool_call, "tool_name", None),
        getattr(tool_call, "tool_kwargs", None),
    )


def _iter_tool_call_arguments(
    message: ChatMessage,
) -> Iterator[tuple[str, Optional[str], Optional[str]]]:
    """
    Yield ``(key, tool name, raw arguments)`` for every tool call in a message.

    Raw arguments are only returned when the provider kept them as a string.
    A value of ``None`` means the arguments were already parsed into a mapping
    (or no tool call has arguments), so there is nothing partial to validate.
    """
    tool_call_blocks = [
        block for block in message.blocks if isinstance(block, ToolCallBlock)
    ]
    if tool_call_blocks:
        for index, block in enumerate(tool_call_blocks):
            raw_arguments = (
                block.tool_kwargs if isinstance(block.tool_kwargs, str) else None
            )
            yield (
                _tool_call_key(block.tool_call_id, block.tool_name, index),
                block.tool_name,
                raw_arguments,
            )
        return

    legacy_tool_calls = message.additional_kwargs.get("tool_calls") or []
    for index, tool_call in enumerate(legacy_tool_calls):
        call_id, tool_name, raw_arguments = _get_legacy_tool_call_fields(tool_call)
        yield (
            _tool_call_key(call_id, tool_name, index),
            tool_name,
            raw_arguments if isinstance(raw_arguments, str) else None,
        )


def _is_complete_tool_call_arguments(raw_arguments: str) -> bool:
    """Return True when raw tool-call arguments form a complete JSON object."""
    if not raw_arguments.strip():
        # Some providers represent a no-argument call with an empty string.
        return True
    try:
        parsed_arguments = json.loads(raw_arguments)
    except (TypeError, ValueError):
        return False
    return isinstance(parsed_arguments, dict)


def _finish_reason_state(response: ChatResponse) -> tuple[bool, bool]:
    """
    Return ``(saw finish_reason field, saw a terminal finish_reason)``.

    This is a no-op for providers that do not expose a ``finish_reason`` in
    ``ChatResponse.raw``. When they do, a tool-call stream ending with only
    ``None`` values means the connection closed prematurely.
    """
    raw = response.raw
    if raw is None:
        return False, False
    model_dump = getattr(raw, "model_dump", None)
    if callable(model_dump):
        raw = model_dump()

    choices = (
        raw.get("choices") if isinstance(raw, dict) else getattr(raw, "choices", None)
    )
    if not isinstance(choices, list):
        return False, False

    reasons = []
    for choice in choices:
        if isinstance(choice, dict) and "finish_reason" in choice:
            reasons.append(choice["finish_reason"])
        elif hasattr(choice, "finish_reason"):
            reasons.append(choice.finish_reason)
    return bool(reasons), any(reason is not None for reason in reasons)


class _ToolCallValidationState:
    """Accumulate streamed tool-call arguments and validate them at stream end."""

    def __init__(self) -> None:
        self._arguments: Dict[str, tuple[Optional[str], str]] = {}
        self._saw_tool_calls = False
        self._saw_finish_reason_field = False
        self._saw_terminal_finish_reason = False

    def observe(self, response: ChatResponse) -> None:
        for key, tool_name, raw_arguments in _iter_tool_call_arguments(
            response.message
        ):
            self._saw_tool_calls = True
            if raw_arguments is None:
                continue

            previous_arguments = self._arguments.get(key)
            if previous_arguments is not None and not tool_name:
                tool_name = previous_arguments[0]
            self._arguments[key] = (tool_name, raw_arguments)

        saw_field, saw_terminal = _finish_reason_state(response)
        self._saw_finish_reason_field = self._saw_finish_reason_field or saw_field
        self._saw_terminal_finish_reason = (
            self._saw_terminal_finish_reason or saw_terminal
        )

    def validate(self, *, require_finish_reason: bool) -> None:
        for tool_name, raw_arguments in self._arguments.values():
            if not _is_complete_tool_call_arguments(raw_arguments):
                preview = (
                    raw_arguments
                    if len(raw_arguments) <= 200
                    else f"{raw_arguments[:200]}..."
                )
                name = tool_name or "<unknown>"
                raise IncompleteToolCallError(
                    f"Tool call {name!r} has incomplete JSON arguments: {preview!r}. "
                    "The model stream may have ended before the tool call was "
                    "complete; refusing to run the tool with partial arguments."
                )

        if (
            require_finish_reason
            and self._saw_tool_calls
            and self._saw_finish_reason_field
            and not self._saw_terminal_finish_reason
        ):
            raise IncompleteToolCallError(
                "Model stream ended without a terminal finish_reason after "
                "emitting tool calls; refusing to run a tool from an incomplete "
                "response."
            )


def _validate_tool_call_response(response: ChatResponse) -> None:
    state = _ToolCallValidationState()
    state.observe(response)
    state.validate(require_finish_reason=False)


def _validate_tool_call_stream(stream: ChatResponseGen) -> ChatResponseGen:
    def gen() -> ChatResponseGen:
        state = _ToolCallValidationState()
        for response in stream:
            state.observe(response)
            yield response
        state.validate(require_finish_reason=True)

    return gen()


async def _avalidate_tool_call_stream(
    stream: ChatResponseAsyncGen,
) -> ChatResponseAsyncGen:
    async def gen() -> ChatResponseAsyncGen:
        state = _ToolCallValidationState()
        async for response in stream:
            state.observe(response)
            yield response
        state.validate(require_finish_reason=True)

    return gen()


class FunctionCallingLLM(LLM):
    """
    Function calling LLMs are LLMs that support function calling.
    They support an expanded range of capabilities.

    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # Help static checkers understand this class hierarchy
        super().__init__(*args, **kwargs)

    def chat_with_tools(
        self,
        tools: Sequence["BaseTool"],
        user_msg: Optional[Union[str, ChatMessage]] = None,
        chat_history: Optional[List[ChatMessage]] = None,
        verbose: bool = False,
        allow_parallel_tool_calls: bool = False,
        tool_required: bool = False,  # if required, LLM should only call tools, and not return a response
        **kwargs: Any,
    ) -> ChatResponse:
        """Chat with function calling."""
        chat_kwargs = self._prepare_chat_with_tools_compat(
            tools,
            user_msg=user_msg,
            chat_history=chat_history,
            verbose=verbose,
            allow_parallel_tool_calls=allow_parallel_tool_calls,
            tool_required=tool_required,
            **kwargs,
        )
        response = self.chat(**chat_kwargs)
        response = self._validate_chat_with_tools_response(
            response,
            tools,
            allow_parallel_tool_calls=allow_parallel_tool_calls,
            **kwargs,
        )
        _validate_tool_call_response(response)
        return response

    async def achat_with_tools(
        self,
        tools: Sequence["BaseTool"],
        user_msg: Optional[Union[str, ChatMessage]] = None,
        chat_history: Optional[List[ChatMessage]] = None,
        verbose: bool = False,
        allow_parallel_tool_calls: bool = False,
        tool_required: bool = False,
        **kwargs: Any,
    ) -> ChatResponse:
        """Async chat with function calling."""
        chat_kwargs = self._prepare_chat_with_tools_compat(
            tools,
            user_msg=user_msg,
            chat_history=chat_history,
            verbose=verbose,
            allow_parallel_tool_calls=allow_parallel_tool_calls,
            tool_required=tool_required,
            **kwargs,
        )
        response = await self.achat(**chat_kwargs)
        response = self._validate_chat_with_tools_response(
            response,
            tools,
            allow_parallel_tool_calls=allow_parallel_tool_calls,
            **kwargs,
        )
        _validate_tool_call_response(response)
        return response

    def stream_chat_with_tools(
        self,
        tools: Sequence["BaseTool"],
        user_msg: Optional[Union[str, ChatMessage]] = None,
        chat_history: Optional[List[ChatMessage]] = None,
        verbose: bool = False,
        allow_parallel_tool_calls: bool = False,
        tool_required: bool = False,
        **kwargs: Any,
    ) -> ChatResponseGen:
        """Stream chat with function calling."""
        chat_kwargs = self._prepare_chat_with_tools_compat(
            tools,
            user_msg=user_msg,
            chat_history=chat_history,
            verbose=verbose,
            allow_parallel_tool_calls=allow_parallel_tool_calls,
            tool_required=tool_required,
            **kwargs,
        )
        return _validate_tool_call_stream(self.stream_chat(**chat_kwargs))

    async def astream_chat_with_tools(
        self,
        tools: Sequence["BaseTool"],
        user_msg: Optional[Union[str, ChatMessage]] = None,
        chat_history: Optional[List[ChatMessage]] = None,
        verbose: bool = False,
        allow_parallel_tool_calls: bool = False,
        tool_required: bool = False,
        **kwargs: Any,
    ) -> ChatResponseAsyncGen:
        """Async stream chat with function calling."""
        chat_kwargs = self._prepare_chat_with_tools_compat(
            tools,
            user_msg=user_msg,
            chat_history=chat_history,
            verbose=verbose,
            allow_parallel_tool_calls=allow_parallel_tool_calls,
            tool_required=tool_required,
            **kwargs,
        )
        return await _avalidate_tool_call_stream(await self.astream_chat(**chat_kwargs))

    def _prepare_chat_with_tools_compat(
        self,
        tools: Sequence["BaseTool"],
        user_msg: Optional[Union[str, ChatMessage]] = None,
        chat_history: Optional[List[ChatMessage]] = None,
        verbose: bool = False,
        allow_parallel_tool_calls: bool = False,
        tool_required: bool = False,  # if required, LLM should only call tools, and not return a response
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Prepare the arguments needed to let the LLM chat with tools."""
        # for compatibility with older llm integrations code, check whether the tool_required argument is supported yet
        if not _supports_tool_required(self.__class__, tool_required):
            return self._prepare_chat_with_tools(
                tools=tools,
                user_msg=user_msg,
                chat_history=chat_history,
                verbose=verbose,
                allow_parallel_tool_calls=allow_parallel_tool_calls,
                **kwargs,
            )
        return self._prepare_chat_with_tools(
            tools=tools,
            user_msg=user_msg,
            chat_history=chat_history,
            verbose=verbose,
            allow_parallel_tool_calls=allow_parallel_tool_calls,
            tool_required=tool_required,
            **kwargs,
        )

    @abstractmethod
    def _prepare_chat_with_tools(
        self,
        tools: Sequence["BaseTool"],
        user_msg: Optional[Union[str, ChatMessage]] = None,
        chat_history: Optional[List[ChatMessage]] = None,
        verbose: bool = False,
        allow_parallel_tool_calls: bool = False,
        tool_required: bool = False,  # if required, LLM should only call tools, and not return a response
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Prepare the arguments needed to let the LLM chat with tools."""

    def _validate_chat_with_tools_response(
        self,
        response: ChatResponse,
        tools: Sequence["BaseTool"],
        allow_parallel_tool_calls: bool = False,
        **kwargs: Any,
    ) -> ChatResponse:
        """Validate the response from chat_with_tools."""
        return response

    def get_tool_calls_from_response(
        self,
        response: ChatResponse,
        error_on_no_tool_call: bool = True,
        **kwargs: Any,
    ) -> List[ToolSelection]:
        """Predict and call the tool."""
        raise NotImplementedError(
            "get_tool_calls_from_response is not supported by default."
        )

    def predict_and_call(
        self,
        tools: Sequence["BaseTool"],
        user_msg: Optional[Union[str, ChatMessage]] = None,
        chat_history: Optional[List[ChatMessage]] = None,
        verbose: bool = False,
        allow_parallel_tool_calls: bool = False,
        error_on_no_tool_call: bool = True,
        error_on_tool_error: bool = False,
        **kwargs: Any,
    ) -> "AgentChatResponse":
        """Predict and call the tool."""
        from llama_index.core.chat_engine.types import AgentChatResponse
        from llama_index.core.tools.calling import (
            call_tool_with_selection,
        )

        if not self.metadata.is_function_calling_model:
            return super().predict_and_call(
                tools,
                user_msg=user_msg,
                chat_history=chat_history,
                verbose=verbose,
                **kwargs,
            )

        response = self.chat_with_tools(
            tools,
            user_msg=user_msg,
            chat_history=chat_history,
            verbose=verbose,
            allow_parallel_tool_calls=allow_parallel_tool_calls,
            **kwargs,
        )
        tool_calls = self.get_tool_calls_from_response(
            response, error_on_no_tool_call=error_on_no_tool_call
        )
        tool_outputs = [
            call_tool_with_selection(tool_call, tools, verbose=verbose)
            for tool_call in tool_calls
        ]
        tool_outputs_with_error = [
            tool_output for tool_output in tool_outputs if tool_output.is_error
        ]
        if error_on_tool_error and len(tool_outputs_with_error) > 0:
            error_text = "\n\n".join(
                [tool_output.content for tool_output in tool_outputs]
            )
            raise ValueError(error_text)
        elif allow_parallel_tool_calls:
            output_text = "\n\n".join(
                [tool_output.content for tool_output in tool_outputs]
            )
            return AgentChatResponse(response=output_text, sources=tool_outputs)
        else:
            if len(tool_outputs) > 1:
                raise ValueError("Invalid")
            elif len(tool_outputs) == 0:
                return AgentChatResponse(
                    response=response.message.content or "", sources=tool_outputs
                )

            return AgentChatResponse(
                response=tool_outputs[0].content, sources=tool_outputs
            )

    async def apredict_and_call(
        self,
        tools: Sequence["BaseTool"],
        user_msg: Optional[Union[str, ChatMessage]] = None,
        chat_history: Optional[List[ChatMessage]] = None,
        verbose: bool = False,
        allow_parallel_tool_calls: bool = False,
        error_on_no_tool_call: bool = True,
        error_on_tool_error: bool = False,
        **kwargs: Any,
    ) -> "AgentChatResponse":
        """Predict and call the tool."""
        from llama_index.core.chat_engine.types import AgentChatResponse
        from llama_index.core.tools.calling import (
            acall_tool_with_selection,
        )

        if not self.metadata.is_function_calling_model:
            return await super().apredict_and_call(
                tools,
                user_msg=user_msg,
                chat_history=chat_history,
                verbose=verbose,
                **kwargs,
            )

        response = await self.achat_with_tools(
            tools,
            user_msg=user_msg,
            chat_history=chat_history,
            verbose=verbose,
            allow_parallel_tool_calls=allow_parallel_tool_calls,
            **kwargs,
        )

        tool_calls = self.get_tool_calls_from_response(
            response, error_on_no_tool_call=error_on_no_tool_call
        )
        tool_tasks = [
            acall_tool_with_selection(tool_call, tools, verbose=verbose)
            for tool_call in tool_calls
        ]
        tool_outputs = await asyncio.gather(*tool_tasks)
        tool_outputs_with_error = [
            tool_output for tool_output in tool_outputs if tool_output.is_error
        ]
        if error_on_tool_error and len(tool_outputs_with_error) > 0:
            error_text = "\n\n".join(
                [tool_output.content for tool_output in tool_outputs]
            )
            raise ValueError(error_text)
        elif allow_parallel_tool_calls:
            output_text = "\n\n".join(
                [tool_output.content for tool_output in tool_outputs]
            )
            return AgentChatResponse(response=output_text, sources=tool_outputs)
        else:
            if len(tool_outputs) > 1:
                raise ValueError("Invalid")
            elif len(tool_outputs) == 0:
                return AgentChatResponse(
                    response=response.message.content or "", sources=tool_outputs
                )

            return AgentChatResponse(
                response=tool_outputs[0].content, sources=tool_outputs
            )


@functools.lru_cache(maxsize=1000)
def _supports_tool_required(cls: Type[FunctionCallingLLM], tool_required: bool) -> bool:
    supported = (
        "tool_required" in inspect.signature(cls._prepare_chat_with_tools).parameters
    )
    if not supported and tool_required:
        logger.warning(
            f"tool_required is not supported by this version of {cls.__name__}. Upgrade it to the latest version."
        )
    return supported

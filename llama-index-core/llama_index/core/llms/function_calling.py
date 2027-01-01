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
    NamedTuple,
    Optional,
    Sequence,
    Type,
    Union,
)

#: Ids shorter than this are not merged as whole repetitions (``1`` vs ``11``).
_MIN_REPEATED_ID_LENGTH = 4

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


def _repeating_unit(value: str) -> str:
    """Return the shortest string whose repetition is ``value``."""
    return value[: (value + value).find(value, 1)]


def _same_repeating_growth(previous_id: str, current_id: str) -> bool:
    """
    True when both ids are repetitions of one stable unit, of any length.

    ``call_1`` (1x), ``call_1call_1`` (2x) and ``call_1call_1call_1`` (3x) all
    repeat ``call_1``, so a stored grown id and the chunk's stable id still
    name the same call. The unit itself must be at least
    :data:`_MIN_REPEATED_ID_LENGTH` characters: a bare ``1`` / ``11`` pair is
    ambiguous as call ids and stays distinct.
    """
    previous_unit = _repeating_unit(previous_id)
    if len(previous_unit) < _MIN_REPEATED_ID_LENGTH:
        return False
    return previous_unit == _repeating_unit(current_id)


def _ids_name_the_same_call(
    previous_id: Optional[str], current_id: Optional[str]
) -> bool:
    """
    Return True when two streamed ids belong to the same tool call.

    Integrations do not agree on how they carry the id across chunks. Some
    repeat it in every chunk, some only send it once the provider has one, and
    some append each chunk's id to the stored one (``t.id += delta.id``), so a
    stable-looking id like ``call_1`` grows into ``call_1call_1`` and then
    ``call_1call_1call_1``. An empty id is also the same call.

    Two non-empty ids are the same call when both are whole repetitions of the
    same unit (``call_1`` / ``call_1call_1`` / ``call_1call_1call_1``) or are
    equal. Different stable ids stay different, including ``1`` and ``11``:
    they share a repeating character but neither id is a repetition of the
    other.
    """
    if not previous_id or not current_id:
        return True
    if previous_id == current_id:
        return True
    return _same_repeating_growth(previous_id, current_id)


def _merge_streamed_arguments(previous: str, incoming: str) -> str:
    """
    Combine the arguments of two chunks of the same tool call.

    Most integrations repeat the arguments accumulated so far, in which case
    the newer string replaces the older one. An integration that only sends
    the new fragment is joined with what came before.
    """
    if not previous or incoming.startswith(previous):
        return incoming
    if previous.startswith(incoming):
        return previous
    return previous + incoming


def _merge_streamed_name(
    previous: Optional[str], current: Optional[str]
) -> Optional[str]:
    """Keep the accumulated tool name when a provider repeats it per chunk."""
    if not previous:
        return current
    if not current:
        return previous
    if current.startswith(previous):
        return current
    return previous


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
) -> Iterator[tuple[Optional[str], Optional[str], Optional[str]]]:
    """
    Yield ``(call id, tool name, raw arguments)`` for every tool call in a message.

    Raw arguments are only returned when the provider kept them as a string.
    A value of ``None`` means the arguments were already parsed into a mapping
    (or no tool call has arguments), so there is nothing partial to validate.
    """
    tool_call_blocks = [
        block for block in message.blocks if isinstance(block, ToolCallBlock)
    ]
    if tool_call_blocks:
        for block in tool_call_blocks:
            raw_arguments = (
                block.tool_kwargs if isinstance(block.tool_kwargs, str) else None
            )
            yield block.tool_call_id, block.tool_name, raw_arguments
        return

    legacy_tool_calls = message.additional_kwargs.get("tool_calls") or []
    for tool_call in legacy_tool_calls:
        call_id, tool_name, raw_arguments = _get_legacy_tool_call_fields(tool_call)
        yield (
            call_id,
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


class _ToolCallAccumulation(NamedTuple):
    """The streamed state of one tool call, keyed by its position in a chunk."""

    call_id: Optional[str]
    tool_name: Optional[str]
    arguments: str


class _ToolCallValidationState:
    """Accumulate streamed tool-call arguments and validate them at stream end."""

    def __init__(self) -> None:
        self._calls: List[_ToolCallAccumulation] = []
        self._saw_tool_calls = False
        self._saw_finish_reason_field = False
        self._saw_terminal_finish_reason = False

    def _slot_for(self, index: int, call_id: Optional[str]) -> int:
        """Find the accumulated call a chunk's tool call belongs to."""
        if index < len(self._calls) and _ids_name_the_same_call(
            self._calls[index].call_id, call_id
        ):
            return index
        if call_id:
            for slot, accumulation in enumerate(self._calls):
                if accumulation.call_id and _ids_name_the_same_call(
                    accumulation.call_id, call_id
                ):
                    return slot
        self._calls.append(_ToolCallAccumulation(None, None, ""))
        return len(self._calls) - 1

    def observe(self, response: ChatResponse) -> None:
        for index, (call_id, tool_name, raw_arguments) in enumerate(
            _iter_tool_call_arguments(response.message)
        ):
            self._saw_tool_calls = True
            slot = self._slot_for(index, call_id)
            previous = self._calls[slot]
            arguments = previous.arguments
            if raw_arguments is not None:
                arguments = _merge_streamed_arguments(arguments, raw_arguments)
            self._calls[slot] = _ToolCallAccumulation(
                call_id=call_id or previous.call_id,
                tool_name=_merge_streamed_name(previous.tool_name, tool_name),
                arguments=arguments,
            )

        saw_field, saw_terminal = _finish_reason_state(response)
        self._saw_finish_reason_field = self._saw_finish_reason_field or saw_field
        self._saw_terminal_finish_reason = (
            self._saw_terminal_finish_reason or saw_terminal
        )

    def validate(self, *, require_finish_reason: bool) -> None:
        for _, tool_name, raw_arguments in self._calls:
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

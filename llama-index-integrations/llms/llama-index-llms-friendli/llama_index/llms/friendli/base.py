from typing import Any, Callable, Dict, Optional, Sequence

from llama_index.core.base.llms.types import (
    ChatMessage,
    ChatResponse,
    ChatResponseAsyncGen,
    ChatResponseGen,
    CompletionResponse,
    CompletionResponseAsyncGen,
    CompletionResponseGen,
    LLMMetadata,
    MessageRole,
)
from llama_index.core.bridge.pydantic import Field, PrivateAttr
from llama_index.core.callbacks import CallbackManager
from llama_index.core.constants import DEFAULT_CONTEXT_WINDOW
from llama_index.core.llms.callbacks import llm_chat_callback, llm_completion_callback
from llama_index.core.llms.llm import LLM
from llama_index.core.types import BaseOutputParser, PydanticProgramMode
from llama_index.llms.friendli.utils import (
    ALL_AVAILABLE_MODELS,
    get_chat_request,
)

import friendli


def _text_or_none(value: Any) -> Optional[str]:
    """Return ``value`` if it is a string, else ``None`` (handles the SDK's UNSET)."""
    return value if isinstance(value, str) else None


def _dump(obj: Any) -> Dict[str, Any]:
    """Serialize an SDK response model to a plain dict."""
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return dict(getattr(obj, "__dict__", {}))


class Friendli(LLM):
    """Friendli LLM."""

    model: str = Field(description="The friendli model to use.")
    max_tokens: int = Field(description="The maximum number of tokens to generate.")
    temperature: Optional[float] = Field(
        description="The temperature to use for sampling."
    )
    context_window: Optional[int] = Field(
        default=None,
        description=(
            "The context window of the model. If not set, it is looked up for "
            "known models and falls back to the default for other models."
        ),
    )

    additional_kwargs: Dict[str, Any] = Field(
        default_factory=dict, description="Additional kwargs for the Friendli API."
    )

    _client: Any = PrivateAttr()
    _aclient: Any = PrivateAttr()

    def __init__(
        self,
        model: str = "mixtral-8x7b-instruct-v0-1",
        friendli_token: Optional[str] = None,
        max_tokens: int = 256,
        temperature: Optional[float] = 0.1,
        context_window: Optional[int] = None,
        additional_kwargs: Optional[Dict[str, Any]] = None,
        callback_manager: Optional[CallbackManager] = None,
        system_prompt: Optional[str] = None,
        messages_to_prompt: Optional[Callable[[Sequence[ChatMessage]], str]] = None,
        completion_to_prompt: Optional[Callable[[str], str]] = None,
        pydantic_program_mode: PydanticProgramMode = PydanticProgramMode.DEFAULT,
        output_parser: Optional[BaseOutputParser] = None,
    ) -> None:
        additional_kwargs = additional_kwargs or {}
        callback_manager = callback_manager or CallbackManager([])

        super().__init__(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            context_window=context_window,
            additional_kwargs=additional_kwargs,
            callback_manager=callback_manager,
            system_prompt=system_prompt,
            messages_to_prompt=messages_to_prompt,
            completion_to_prompt=completion_to_prompt,
            pydantic_program_mode=pydantic_program_mode,
            output_parser=output_parser,
        )

        # When ``friendli_token`` is None, the SDK reads ``FRIENDLI_TOKEN`` from
        # the environment at request time. ``x_friendli_team`` only feeds the SDK's
        # dataset helpers; setting it to None silences a spurious init warning.
        self._client = friendli.SyncFriendli(token=friendli_token, x_friendli_team=None)
        self._aclient = friendli.AsyncFriendli(
            token=friendli_token, x_friendli_team=None
        )

    @classmethod
    def class_name(cls) -> str:
        """Get class name."""
        return "Friendli_LLM"

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(
            context_window=self.context_window
            or ALL_AVAILABLE_MODELS.get(self.model, DEFAULT_CONTEXT_WINDOW),
            num_output=self.max_tokens,
            is_chat_model=True,
            model_name=self.model,
        )

    @property
    def _model_kwargs(self) -> Dict[str, Any]:
        base_kwargs = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        return {**base_kwargs, **self.additional_kwargs}

    def _get_all_kwargs(self, **kwargs: Any) -> Dict[str, Any]:
        return {
            **self._model_kwargs,
            **kwargs,
        }

    @llm_chat_callback()
    def chat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponse:
        all_kwargs = self._get_all_kwargs(**kwargs)

        response = self._client.serverless.chat.complete(
            stream=False,
            **get_chat_request(messages),
            **all_kwargs,
        )
        return ChatResponse(
            message=ChatMessage(
                role=MessageRole.ASSISTANT,
                content=_text_or_none(response.choices[0].message.content),
            ),
            raw=_dump(response),
            additional_kwargs={"usage": _dump(response.usage)},
        )

    @llm_completion_callback()
    def complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponse:
        all_kwargs = self._get_all_kwargs(**kwargs)

        response = self._client.serverless.completions.complete(
            serverless_completions_body={
                "prompt": prompt,
                "stream": False,
                **all_kwargs,
            },
        )
        return CompletionResponse(
            text=response.choices[0].text,
            additional_kwargs={"usage": _dump(response.usage)},
            raw=_dump(response),
        )

    @llm_chat_callback()
    def stream_chat(
        self, messages: Sequence[ChatMessage], **kwargs: Any
    ) -> ChatResponseGen:
        all_kwargs = self._get_all_kwargs(**kwargs)

        stream = self._client.serverless.chat.complete(
            stream=True,
            **get_chat_request(messages),
            **all_kwargs,
        )

        def gen() -> ChatResponseGen:
            content = ""
            for chunk in stream:
                choices = chunk.data.choices
                content_delta = (
                    _text_or_none(choices[0].delta.content) if choices else None
                ) or ""
                content += content_delta
                yield ChatResponse(
                    message=ChatMessage(role=MessageRole.ASSISTANT, content=content),
                    delta=content_delta,
                    raw=_dump(chunk.data),
                )

        return gen()

    @llm_completion_callback()
    def stream_complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponseGen:
        all_kwargs = self._get_all_kwargs(**kwargs)

        stream = self._client.serverless.completions.complete(
            serverless_completions_body={
                "prompt": prompt,
                "stream": True,
                **all_kwargs,
            },
        )

        def gen() -> CompletionResponseGen:
            content = ""
            for chunk in stream:
                choices = chunk.data.choices
                content_delta = (choices[0].text if choices else "") or ""
                content += content_delta
                yield CompletionResponse(
                    text=content,
                    delta=content_delta,
                    raw=_dump(chunk.data),
                )

        return gen()

    @llm_chat_callback()
    async def achat(
        self, messages: Sequence[ChatMessage], **kwargs: Any
    ) -> ChatResponse:
        all_kwargs = self._get_all_kwargs(**kwargs)

        response = await self._aclient.serverless.chat.complete(
            stream=False,
            **get_chat_request(messages),
            **all_kwargs,
        )
        return ChatResponse(
            message=ChatMessage(
                role=MessageRole.ASSISTANT,
                content=_text_or_none(response.choices[0].message.content),
            ),
            raw=_dump(response),
            additional_kwargs={"usage": _dump(response.usage)},
        )

    @llm_completion_callback()
    async def acomplete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponse:
        all_kwargs = self._get_all_kwargs(**kwargs)

        response = await self._aclient.serverless.completions.complete(
            serverless_completions_body={
                "prompt": prompt,
                "stream": False,
                **all_kwargs,
            },
        )
        return CompletionResponse(
            text=response.choices[0].text,
            additional_kwargs={"usage": _dump(response.usage)},
            raw=_dump(response),
        )

    @llm_chat_callback()
    async def astream_chat(
        self, messages: Sequence[ChatMessage], **kwargs: Any
    ) -> ChatResponseAsyncGen:
        all_kwargs = self._get_all_kwargs(**kwargs)

        stream = await self._aclient.serverless.chat.complete(
            stream=True,
            **get_chat_request(messages),
            **all_kwargs,
        )

        async def gen() -> ChatResponseAsyncGen:
            content = ""
            async for chunk in stream:
                choices = chunk.data.choices
                content_delta = (
                    _text_or_none(choices[0].delta.content) if choices else None
                ) or ""
                content += content_delta
                yield ChatResponse(
                    message=ChatMessage(role=MessageRole.ASSISTANT, content=content),
                    delta=content_delta,
                    raw=_dump(chunk.data),
                )

        return gen()

    @llm_completion_callback()
    async def astream_complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponseAsyncGen:
        all_kwargs = self._get_all_kwargs(**kwargs)

        stream = await self._aclient.serverless.completions.complete(
            serverless_completions_body={
                "prompt": prompt,
                "stream": True,
                **all_kwargs,
            },
        )

        async def gen() -> CompletionResponseAsyncGen:
            content = ""
            async for chunk in stream:
                choices = chunk.data.choices
                content_delta = (choices[0].text if choices else "") or ""
                content += content_delta
                yield CompletionResponse(
                    text=content,
                    delta=content_delta,
                    raw=_dump(chunk.data),
                )

        return gen()

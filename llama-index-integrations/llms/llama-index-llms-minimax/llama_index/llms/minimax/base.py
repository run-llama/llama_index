import os
from base64 import b64encode
from typing import Any, Literal, Optional, cast

from llama_index.core.base.llms.types import (
    ChatMessage,
    MessageRole,
    TextBlock,
    ThinkingBlock,
    VideoBlock,
)
from openai.types.chat import ChatCompletionMessageParam

from llama_index.llms.openai_like import OpenAILike
from llama_index.llms.minimax.utils import get_context_window, FUNCTION_CALLING_MODELS

DEFAULT_API_BASE = "https://api.minimax.io/v1"
DEFAULT_MODEL = "MiniMax-M2.7"


class MiniMax(OpenAILike):
    """
    MiniMax LLM.

    Use MiniMax models through the OpenAI-compatible Chat Completions API.

    Examples:
        `pip install llama-index-llms-minimax`

        ```python
        from llama_index.llms.minimax import MiniMax

        # Set up the MiniMax class with the required model and API key
        llm = MiniMax(model="MiniMax-M2.7", api_key="your_api_key")

        # Call the complete method with a query
        response = llm.complete("Explain the importance of low latency LLMs")

        print(response)
        ```

    """

    reasoning_effort: Optional[
        Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]
    ] = None

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        api_key: Optional[str] = None,
        api_base: str = DEFAULT_API_BASE,
        temperature: float = 1.0,
        **openai_llm_kwargs: Any,
    ) -> None:
        if model != "MiniMax-M4" and openai_llm_kwargs.get("reasoning_effort") == "max":
            raise ValueError(
                f"The MiniMax integration for {model} does not support reasoning_effort='max'"
            )
        api_key = api_key or os.environ.get("MINIMAX_API_KEY", None)
        if api_key is None:
            raise ValueError(
                "MiniMax API key is required. Either pass `api_key` or set the "
                "`MINIMAX_API_KEY` environment variable."
            )
        context_window = openai_llm_kwargs.pop(
            "context_window", get_context_window(model)
        )
        super().__init__(
            model=model,
            api_key=api_key,
            api_base=api_base,
            temperature=temperature,
            is_chat_model=openai_llm_kwargs.pop("is_chat_model", True),
            is_function_calling_model=openai_llm_kwargs.pop(
                "is_function_calling_model", model in FUNCTION_CALLING_MODELS
            ),
            context_window=context_window,
            **openai_llm_kwargs,
        )
        if self.model == "MiniMax-M4":
            _validate_m4_reasoning_effort(self.reasoning_effort)
            _validate_m4_reasoning_effort(
                self.additional_kwargs.get("reasoning_effort")
            )

    def _get_model_kwargs(self, **kwargs: Any) -> dict[str, Any]:
        request = super()._get_model_kwargs(**kwargs)
        if self.model == "MiniMax-M4":
            if self.reasoning_effort is not None:
                request.setdefault("reasoning_effort", self.reasoning_effort)
            _validate_m4_reasoning_effort(request.get("reasoning_effort"))
            if "max_tokens" in request:
                limit = request.pop("max_tokens")
                request.setdefault("max_completion_tokens", limit)
        return request

    def _to_chat_message_dict(self, message: ChatMessage) -> ChatCompletionMessageParam:
        if self.model != "MiniMax-M4":
            return super()._to_chat_message_dict(message)
        if any(isinstance(block, VideoBlock) for block in message.blocks):
            if message.role != MessageRole.USER:
                raise ValueError("MiniMax video input requires a user message")
            content: list[dict[str, Any]] = []
            for block in message.blocks:
                if isinstance(block, VideoBlock):
                    content.append(_video_part(block))
                elif isinstance(block, TextBlock):
                    content.append({"type": "text", "text": block.text})
                else:
                    part = super()._to_chat_message_dict(
                        message.model_copy(update={"blocks": [block]})
                    )
                    content.extend(cast(list[dict[str, Any]], part["content"]))
            return cast(
                ChatCompletionMessageParam, {"role": "user", "content": content}
            )

        wire = super()._to_chat_message_dict(message)
        if message.role == MessageRole.ASSISTANT:
            reasoning = "".join(
                block.content
                for block in message.blocks
                if isinstance(block, ThinkingBlock) and block.content
            )
            if reasoning:
                cast(dict[str, Any], wire)["reasoning_content"] = reasoning
        return wire

    @classmethod
    def class_name(cls) -> str:
        """Get class name."""
        return "MiniMax"


def _validate_m4_reasoning_effort(effort: object) -> None:
    if effort is not None and effort not in ("low", "medium", "high", "xhigh", "max"):
        raise ValueError(
            "MiniMax-M4 supports low, medium, high, xhigh and max reasoning effort"
        )


def _video_part(block: VideoBlock) -> dict[str, Any]:
    if block.url:
        url = str(block.url)
    else:
        if not block.video_mimetype:
            raise ValueError("A video MIME type is required for inline MiniMax video")
        encoded = b64encode(block.resolve_video().read()).decode("ascii")
        url = f"data:{block.video_mimetype};base64,{encoded}"
    video: dict[str, Any] = {"url": url}
    if block.fps is not None:
        video["fps"] = block.fps
    if block.detail:
        video["detail"] = block.detail
    return {"type": "video_url", "video_url": video}

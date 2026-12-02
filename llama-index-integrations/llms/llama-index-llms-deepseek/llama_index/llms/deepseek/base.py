import os
from typing import Any, Dict, List, Optional, Sequence, Union

from llama_index.core.base.llms.types import ChatMessage, MessageRole, ThinkingBlock
from llama_index.llms.openai_like import OpenAILike
from llama_index.llms.deepseek.utils import (
    get_context_window,
    is_function_calling_model,
)
from openai.types.chat import ChatCompletionMessageParam


class DeepSeek(OpenAILike):
    """
    DeepSeek LLM.

    Examples:
        `pip install llama-index-llms-deepseek`

        ```python
        from llama_index.llms.deepseek import DeepSeek

        # Set up the DeepSeek class with the required model and API key
        llm = DeepSeek(model="deepseek-flash", api_key="your_api_key")

        # Call the complete method with a query
        response = llm.complete("Explain the importance of low latency LLMs")

        print(response)
        ```

    """

    def __init__(
        self,
        model: str,
        api_key: Optional[str] = None,
        api_base: str = "https://api.deepseek.com",
        **openai_llm_kwargs: Any,
    ) -> None:
        api_key = api_key or os.environ.get("DEEPSEEK_API_KEY", None)
        context_window = openai_llm_kwargs.pop(
            "context_window", get_context_window(model)
        )
        super().__init__(
            model=model,
            api_key=api_key,
            api_base=api_base,
            is_chat_model=openai_llm_kwargs.pop("is_chat_model", True),
            is_function_calling_model=openai_llm_kwargs.pop(
                "is_function_calling_model", is_function_calling_model(model)
            ),
            context_window=context_window,
            **openai_llm_kwargs,
        )

    @classmethod
    def class_name(cls) -> str:
        """Get class name."""
        return "DeepSeek"

    def _to_openai_message_dicts(
        self, messages: Sequence[ChatMessage]
    ) -> Union[List[ChatCompletionMessageParam], str]:
        """
        Send each assistant message's reasoning back as `reasoning_content`.

        In thinking mode, once tools are involved DeepSeek rejects a request
        with a 400 when an assistant message lacks `reasoning_content`. An
        empty string is accepted when the model produced no reasoning.
        https://api-docs.deepseek.com/guides/thinking_mode
        """
        message_dicts = super()._to_openai_message_dicts(messages)
        if isinstance(message_dicts, str):
            return message_dicts
        for message, message_dict in zip(messages, message_dicts):
            if message.role != MessageRole.ASSISTANT:
                continue
            message_dict["reasoning_content"] = "".join(  # type: ignore[typeddict-unknown-key]
                block.content or ""
                for block in message.blocks
                if isinstance(block, ThinkingBlock)
            )
        return message_dicts

    def _get_model_kwargs(self, **kwargs: Any) -> Dict[str, Any]:
        all_kwargs = super()._get_model_kwargs(**kwargs)
        tool_choice = all_kwargs.get("tool_choice")
        forced = tool_choice == "required" or isinstance(tool_choice, dict)
        extra_body = all_kwargs.get("extra_body") or {}
        if (
            forced
            and "thinking" not in extra_body
            and "reasoning_effort" not in all_kwargs
        ):
            # Thinking is on by default and DeepSeek rejects a forced tool
            # choice while thinking ("Thinking mode does not support this
            # tool_choice"), so turn it off for this request unless the caller
            # configured thinking explicitly.
            # https://api-docs.deepseek.com/api/create-chat-completion
            all_kwargs["extra_body"] = {**extra_body, "thinking": {"type": "disabled"}}
        return all_kwargs

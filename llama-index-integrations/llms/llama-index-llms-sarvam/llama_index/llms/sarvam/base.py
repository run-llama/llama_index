from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version as _package_version
from typing import Any, Dict, Optional

from llama_index.core.base.llms.types import LLMMetadata
from llama_index.core.bridge.pydantic import Field
from llama_index.core.constants import (
    DEFAULT_CONTEXT_WINDOW,
    DEFAULT_TEMPERATURE,
)
from llama_index.core.base.llms.generic_utils import get_from_param_or_env
from llama_index.llms.openai_like import OpenAILike

DEFAULT_API_BASE = "https://api.sarvam.ai/v2"
DEFAULT_MODEL = "sarvam-105b"
# Output cap for a model the integration does not know. Sarvam's API defaults to
# 2048 output tokens when a request omits max_tokens, and reasoning counts
# against that cap, so the integration always sends one.
DEFAULT_MAX_TOKENS = 32_768


try:
    _PACKAGE_VERSION = _package_version("llama-index-llms-sarvam")
except PackageNotFoundError:
    _PACKAGE_VERSION = "0.0.0"

DEFAULT_USER_AGENT = f"llama-index-llms-sarvam/{_PACKAGE_VERSION}"


@dataclass(frozen=True)
class SarvamModel:
    """Capability metadata for a Sarvam Token Factory chat model."""

    context_window: int
    default_max_tokens: int
    supports_tools: bool


SARVAM_MODELS: Dict[str, SarvamModel] = {
    "sarvam-105b": SarvamModel(
        context_window=128_000,
        default_max_tokens=16_384,
        supports_tools=True,
    ),
    "sarvam-105b-conversations": SarvamModel(
        context_window=32_000,
        default_max_tokens=2_048,
        supports_tools=True,
    ),
    "glm5.3": SarvamModel(
        context_window=1_048_576,
        default_max_tokens=32_768,
        supports_tools=True,
    ),
    "glm5.3-flash": SarvamModel(
        context_window=1_048_576,
        default_max_tokens=32_768,
        supports_tools=True,
    ),
    "gemma4": SarvamModel(
        context_window=262_144,
        default_max_tokens=32_768,
        supports_tools=True,
    ),
    "deepseekv4.1-flash-1017": SarvamModel(
        context_window=1_048_576,
        default_max_tokens=32_768,
        supports_tools=True,
    ),
    "deepseekv4.1-flash-1017-interactive": SarvamModel(
        context_window=1_048_576,
        default_max_tokens=32_768,
        supports_tools=True,
    ),
    "deepseekv4.1-flash-1214": SarvamModel(
        context_window=1_048_576,
        default_max_tokens=32_768,
        supports_tools=True,
    ),
    "qwen38-27b": SarvamModel(
        context_window=262_144,
        default_max_tokens=32_768,
        supports_tools=True,
    ),
}


class Sarvam(OpenAILike):
    """
    Sarvam LLM.

    Sarvam Token Factory exposes an OpenAI-compatible chat completions API at
    ``https://api.sarvam.ai/v2``. Set the API key either as the environment
    variable ``SARVAM_API_KEY`` or directly in the constructor.

    Examples:
        `pip install llama-index-llms-sarvam`

        ```python
        from llama_index.llms.sarvam import Sarvam

        llm = Sarvam(
            api_key="<your-api-key>",
            model="sarvam-105b",
            reasoning_effort="none",
        )

        response = llm.complete("Hello World!")
        print(response)
        ```

    """

    model: str = Field(description="The Sarvam model to use.")
    context_window: int = Field(
        default=DEFAULT_CONTEXT_WINDOW,
        description="The maximum number of context tokens for the model.",
        gt=0,
    )
    is_chat_model: bool = Field(
        default=True,
        description=LLMMetadata.model_fields["is_chat_model"].description,
    )
    reasoning_effort: Optional[str] = Field(
        default=None,
        description=(
            "Reasoning effort for models that support it. Use 'none' to disable "
            "reasoning on Sarvam Token Factory v2."
        ),
    )

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: Optional[int] = None,
        additional_kwargs: Optional[Dict[str, Any]] = None,
        max_retries: int = 5,
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        context_window: Optional[int] = None,
        reasoning_effort: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        model_info = SARVAM_MODELS.get(model)
        if context_window is None:
            context_window = (
                model_info.context_window if model_info else DEFAULT_CONTEXT_WINDOW
            )
        if max_tokens is None:
            max_tokens = (
                min(model_info.default_max_tokens, context_window // 4)
                if model_info
                else min(context_window // 4, DEFAULT_MAX_TOKENS)
            )

        additional_kwargs = dict(additional_kwargs or {})

        kwargs.setdefault(
            "is_function_calling_model",
            model_info.supports_tools if model_info else False,
        )

        headers = dict(kwargs.pop("default_headers", {}) or {})
        user_agent_key = next(
            (name for name in headers if str(name).lower() == "user-agent"), None
        )
        if user_agent_key is None:
            headers["User-Agent"] = DEFAULT_USER_AGENT
        elif user_agent_key != "User-Agent":
            # The OpenAI SDK sets its own User-Agent; a differently cased key
            # would leave both values on the wire. Normalize so the caller wins.
            headers["User-Agent"] = headers.pop(user_agent_key)
        kwargs["default_headers"] = headers

        api_base = get_from_param_or_env(
            "api_base", api_base, "SARVAM_API_BASE", DEFAULT_API_BASE
        )
        api_key = get_from_param_or_env("api_key", api_key, "SARVAM_API_KEY")

        super().__init__(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            context_window=context_window,
            api_base=api_base,
            api_key=api_key,
            additional_kwargs=additional_kwargs,
            max_retries=max_retries,
            reasoning_effort=reasoning_effort,
            **kwargs,
        )

    def _get_model_kwargs(self, **kwargs: Any) -> Dict[str, Any]:
        # The constructor value is a default; a per-call reasoning_effort wins.
        if self.reasoning_effort is not None:
            kwargs.setdefault("reasoning_effort", self.reasoning_effort)
        return super()._get_model_kwargs(**kwargs)

    @classmethod
    def class_name(cls) -> str:
        return "Sarvam_LLM"

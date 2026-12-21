import json

import httpx
import pytest

from llama_index.core.base.llms.base import BaseLLM
from llama_index.core.constants import DEFAULT_CONTEXT_WINDOW
from llama_index.llms.sarvam import Sarvam
from llama_index.llms.sarvam.base import DEFAULT_USER_AGENT, SARVAM_MODELS


def test_llm_class():
    names_of_base_classes = [b.__name__ for b in Sarvam.__mro__]
    assert BaseLLM.__name__ in names_of_base_classes


def test_defaults():
    llm = Sarvam(api_key="test-key")

    assert llm.model == "sarvam-105b"
    assert llm.api_base == "https://api.sarvam.ai/v2"
    assert llm.context_window == 128_000
    assert llm.max_tokens == 16_384
    assert llm.metadata.context_window == 128_000
    assert llm.metadata.num_output == 16_384
    assert llm.metadata.is_chat_model is True
    assert llm.metadata.is_function_calling_model is True
    assert llm.metadata.model_name == "sarvam-105b"


@pytest.mark.parametrize("model", list(SARVAM_MODELS))
def test_model_metadata(model):
    llm = Sarvam(model=model, api_key="test-key")
    model_info = SARVAM_MODELS[model]

    assert llm.context_window == model_info.context_window
    assert llm.metadata.context_window == model_info.context_window
    assert llm.metadata.num_output == model_info.default_max_tokens
    assert llm.metadata.is_function_calling_model is model_info.supports_tools


@pytest.mark.parametrize("model", list(SARVAM_MODELS))
def test_default_output_cap_stays_below_context_window(model):
    llm = Sarvam(model=model, api_key="test-key")

    assert llm.metadata.num_output < llm.metadata.context_window


def test_unknown_model_falls_back():
    llm = Sarvam(model="unknown-model", api_key="test-key")

    assert llm.context_window == DEFAULT_CONTEXT_WINDOW
    assert llm.metadata.context_window == DEFAULT_CONTEXT_WINDOW
    assert llm.max_tokens == DEFAULT_CONTEXT_WINDOW // 4
    assert llm.metadata.num_output == DEFAULT_CONTEXT_WINDOW // 4
    assert llm.metadata.is_function_calling_model is False


def test_explicit_context_window_and_max_tokens_win():
    llm = Sarvam(
        model="glm5.3",
        api_key="test-key",
        context_window=4096,
        max_tokens=256,
    )

    assert llm.context_window == 4096
    assert llm.metadata.context_window == 4096
    assert llm.metadata.num_output == 256


def test_explicit_context_window_clamps_the_default_cap():
    llm = Sarvam(model="glm5.3", api_key="test-key", context_window=4096)

    assert llm.max_tokens == 1024
    assert llm.metadata.num_output == 1024
    assert llm.metadata.num_output < llm.metadata.context_window


def test_request_carries_max_tokens_and_reasoning_effort():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "glm5.3",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            },
        )

    llm = Sarvam(
        model="glm5.3",
        api_key="test-key",
        reasoning_effort="none",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    llm.complete("hi", reasoning_effort="high")

    assert seen["body"]["max_tokens"] == 32_768
    assert seen["body"]["reasoning_effort"] == "high"


def test_reasoning_effort_passthrough():
    llm = Sarvam(model="sarvam-105b", api_key="test-key", reasoning_effort="none")

    assert llm.reasoning_effort == "none"
    assert "reasoning_effort" not in llm.additional_kwargs
    assert llm._get_model_kwargs()["reasoning_effort"] == "none"


def test_per_call_reasoning_effort_wins():
    llm = Sarvam(model="sarvam-105b", api_key="test-key", reasoning_effort="none")

    assert llm._get_model_kwargs(reasoning_effort="high")["reasoning_effort"] == "high"


def test_additional_kwargs_are_preserved():
    llm = Sarvam(
        model="glm5.3",
        api_key="test-key",
        additional_kwargs={"top_p": 0.9},
    )

    assert llm.additional_kwargs["top_p"] == 0.9


def test_env_api_key_and_base(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "env-key")
    monkeypatch.setenv("SARVAM_API_BASE", "https://example.com/v2")

    llm = Sarvam()

    assert llm.api_key == "env-key"
    assert llm.api_base == "https://example.com/v2"


def test_user_agent_default():
    llm = Sarvam(api_key="test-key")

    assert llm._get_client().default_headers["User-Agent"] == DEFAULT_USER_AGENT


def test_user_agent_caller_value_wins():
    llm = Sarvam(api_key="test-key", default_headers={"user-agent": "caller/1.0"})

    headers = llm._get_client().default_headers
    user_agent_keys = [name for name in headers if name.lower() == "user-agent"]

    assert user_agent_keys == ["User-Agent"]
    assert headers["User-Agent"] == "caller/1.0"


def test_new_models_are_listed():
    assert "deepseekv4.1-flash-1214" in SARVAM_MODELS
    assert "qwen38-27b" in SARVAM_MODELS


def test_class_name():
    assert Sarvam.class_name() == "Sarvam_LLM"

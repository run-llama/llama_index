import json

import openai

from llama_index.core.base.llms.base import BaseLLM
from llama_index.llms.featherlessai import FeatherlessLLM


def test_llm_class():
    names_of_base_classes = [b.__name__ for b in FeatherlessLLM.__mro__]
    assert BaseLLM.__name__ in names_of_base_classes


def test_completion_uses_featherless_chat_endpoint():
    # Match the SDK's transport even when both HTTP packages are installed.
    if hasattr(openai, "DefaultHttpx2Client"):
        import httpx2 as httpx
    else:
        import httpx

    def handle_request(request: httpx.Request) -> httpx.Response:
        assert request.url == "https://api.featherless.ai/v1/chat/completions"
        body = json.loads(request.content)
        assert body["model"] == "test/model"
        assert body["messages"] == [{"role": "user", "content": "Hello"}]
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hi"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handle_request)) as client:
        llm = FeatherlessLLM(
            model="test/model",
            api_key="test-key",
            context_window=4096,
            http_client=client,
        )
        assert llm.complete("Hello").text == "Hi"

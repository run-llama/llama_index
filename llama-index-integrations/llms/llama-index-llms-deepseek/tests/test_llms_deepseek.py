import asyncio
import json
from typing import Any, Dict, List

import pytest
from pydantic import BaseModel

from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.base.llms.base import BaseLLM
from llama_index.core.base.llms.types import ChatMessage, TextBlock, ThinkingBlock
from llama_index.core.prompts import PromptTemplate
from llama_index.core.tools import FunctionTool
from llama_index.llms.deepseek import DeepSeek

try:  # openai>=3 builds its clients on httpx2
    import httpx2 as httpx
except ImportError:
    import httpx  # type: ignore[no-redef]


def test_llm_class():
    names_of_base_classes = [b.__name__ for b in DeepSeek.__mro__]
    assert BaseLLM.__name__ in names_of_base_classes


def _completion(message: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "deepseek-flash",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls" if message.get("tool_calls") else "stop",
                "message": message,
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def _sse(message: Dict[str, Any]) -> bytes:
    base = {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "deepseek-flash",
    }
    # Same shape as DeepSeek's stream: an opening role chunk, then reasoning deltas.
    deltas: List[Dict[str, Any]] = [
        {"role": "assistant", "content": None, "reasoning_content": ""},
        {"content": None, "reasoning_content": message["reasoning_content"]},
    ]
    if message.get("content"):
        deltas.append({"content": message["content"]})
    for index, tool_call in enumerate(message.get("tool_calls") or []):
        deltas.append({"tool_calls": [{"index": index, **tool_call}]})
    chunks = [{**base, "choices": [{"index": 0, "delta": d}]} for d in deltas]
    finish = "tool_calls" if message.get("tool_calls") else "stop"
    chunks.append(
        {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}
    )
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return body.encode()


class _FakeDeepSeek:
    """Replays scripted assistant messages and records each request body."""

    def __init__(self, replies: List[Dict[str, Any]]) -> None:
        self.replies = replies
        self.requests: List[Dict[str, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        reply = self.replies[len(self.requests) - 1]
        if body.get("stream"):
            return httpx.Response(
                200,
                content=_sse(reply),
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(200, json=_completion(reply))

    def llm(self, model: str = "deepseek-flash", **kwargs: Any) -> DeepSeek:
        transport = httpx.MockTransport(self)
        return DeepSeek(
            model=model,
            api_key="fake",
            http_client=httpx.Client(transport=transport),
            async_http_client=httpx.AsyncClient(transport=transport),
            **kwargs,
        )


def get_weather(city: str) -> str:
    """Get the weather for a city."""
    return "sunny"


@pytest.mark.parametrize("model", ["deepseek-flash", "deepseek-v4-pro"])
def test_current_models_metadata(model: str) -> None:
    llm = DeepSeek(model=model, api_key="fake")
    assert llm.metadata.is_function_calling_model
    assert llm.metadata.context_window == 1048576


def test_function_agent_sends_reasoning_content_back() -> None:
    fake = _FakeDeepSeek(
        [
            {
                "role": "assistant",
                "content": None,
                "reasoning_content": "I should call the tool.",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "Paris"}',
                        },
                    }
                ],
            },
            {
                "role": "assistant",
                "content": "It is sunny.",
                "reasoning_content": "Done.",
            },
        ]
    )
    agent = FunctionAgent(
        tools=[FunctionTool.from_defaults(get_weather)], llm=fake.llm()
    )

    async def run() -> Any:
        return await agent.run("What is the weather in Paris?")

    result = asyncio.run(run())

    assert str(result) == "It is sunny."
    assistant_messages = [
        m for m in fake.requests[1]["messages"] if m["role"] == "assistant"
    ]
    assert len(assistant_messages) == 1
    assert assistant_messages[0]["reasoning_content"] == "I should call the tool."
    assert assistant_messages[0]["tool_calls"][0]["id"] == "call_1"


def test_assistant_message_without_reasoning_gets_empty_reasoning_content() -> None:
    fake = _FakeDeepSeek(
        [{"role": "assistant", "content": "ok", "reasoning_content": ""}]
    )
    llm = fake.llm()

    llm.chat(
        [
            ChatMessage(role="user", content="hi"),
            ChatMessage(
                role="assistant",
                blocks=[ThinkingBlock(content="thought"), TextBlock(text="hello")],
            ),
            ChatMessage(role="assistant", content="no reasoning here"),
            ChatMessage(role="user", content="again"),
        ]
    )

    messages = fake.requests[0]["messages"]
    assert [m.get("reasoning_content") for m in messages] == [None, "thought", "", None]
    assert messages[1]["content"] == "hello"


class Weather(BaseModel):
    city: str
    condition: str


def test_structured_predict_disables_thinking_for_forced_tool_choice() -> None:
    fake = _FakeDeepSeek(
        [
            {
                "role": "assistant",
                "content": None,
                "reasoning_content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "Weather",
                            "arguments": '{"city": "Paris", "condition": "sunny"}',
                        },
                    }
                ],
            }
        ]
    )

    output = fake.llm().structured_predict(
        Weather, PromptTemplate("Weather in {city}?"), city="Paris"
    )

    assert output == Weather(city="Paris", condition="sunny")
    request = fake.requests[0]
    assert request["tool_choice"] == "required"
    assert request["thinking"] == {"type": "disabled"}


def test_explicit_thinking_is_left_unchanged() -> None:
    fake = _FakeDeepSeek(
        [{"role": "assistant", "content": "ok", "reasoning_content": ""}]
    )
    llm = fake.llm(additional_kwargs={"extra_body": {"thinking": {"type": "enabled"}}})

    llm.chat([ChatMessage(role="user", content="hi")], tool_choice="required")

    assert fake.requests[0]["thinking"] == {"type": "enabled"}


def test_auto_tool_choice_keeps_default_thinking() -> None:
    fake = _FakeDeepSeek(
        [{"role": "assistant", "content": "ok", "reasoning_content": ""}]
    )

    fake.llm().chat([ChatMessage(role="user", content="hi")], tool_choice="auto")

    assert "thinking" not in fake.requests[0]

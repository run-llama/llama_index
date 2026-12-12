import asyncio
import json
from typing import Any, Dict, List

import httpx
import pytest

import friendli
from llama_index.core.base.llms.base import BaseLLM
from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.core.constants import DEFAULT_CONTEXT_WINDOW
from llama_index.llms.friendli import Friendli

CHAT_PATH = "/serverless/v1/chat/completions"
COMPLETIONS_PATH = "/serverless/v1/completions"
USAGE = {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}


def _sse(events: List[Dict[str, Any]]) -> bytes:
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events)
    return (body + "data: [DONE]\n\n").encode()


def _chat_json() -> Dict[str, Any]:
    return {
        "id": "chat-1",
        "object": "chat.completion",
        "created": 1,
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello there"},
                "finish_reason": "stop",
            }
        ],
        "usage": USAGE,
    }


def _chat_chunks() -> List[Dict[str, Any]]:
    def chunk(choices: List[Dict[str, Any]], **extra: Any) -> Dict[str, Any]:
        return {
            "id": "chat-1",
            "object": "chat.completion.chunk",
            "created": 1,
            "choices": choices,
            **extra,
        }

    return [
        chunk([{"index": 0, "delta": {"role": "assistant", "content": "Good"}}]),
        chunk([{"index": 0, "delta": {"content": " day"}}]),
        chunk([{"index": 0, "delta": {}, "finish_reason": "stop"}]),
        # Final usage-only chunk with no choices.
        chunk([], usage=USAGE),
    ]


def _completion_json() -> Dict[str, Any]:
    return {
        "id": "cmpl-1",
        "object": "text_completion",
        "choices": [
            {
                "index": 0,
                "text": "Hello there",
                "seed": 42,
                "finish_reason": "stop",
                "tokens": [1, 2],
            }
        ],
        "usage": USAGE,
    }


def _completion_chunks() -> List[Dict[str, Any]]:
    def chunk(text: str) -> Dict[str, Any]:
        return {
            "id": "cmpl-1",
            "object": "text_completion",
            "created": 1,
            "choices": [{"index": 0, "text": text}],
        }

    return [chunk("Good"), chunk(" day")]


class FakeFriendliAPI:
    """Serves canned Friendli serverless responses and records requests."""

    def __init__(self) -> None:
        self.requests: List[Dict[str, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append(
            {
                "path": request.url.path,
                "body": body,
                "auth": request.headers.get("authorization"),
            }
        )
        stream = body.get("stream", False)
        if request.url.path == CHAT_PATH:
            if stream:
                return self._stream(_chat_chunks())
            return httpx.Response(200, json=_chat_json())
        if request.url.path == COMPLETIONS_PATH:
            if stream:
                return self._stream(_completion_chunks())
            return httpx.Response(200, json=_completion_json())
        return httpx.Response(404, json={"detail": "not found"})

    @staticmethod
    def _stream(events: List[Dict[str, Any]]) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse(events),
        )


@pytest.fixture()
def api() -> FakeFriendliAPI:
    return FakeFriendliAPI()


@pytest.fixture()
def llm(api: FakeFriendliAPI) -> Friendli:
    llm = Friendli(model="mixtral-8x7b-instruct-v0-1", friendli_token="test-token")
    transport = httpx.MockTransport(api)
    llm._client = friendli.SyncFriendli(
        token="test-token", client=httpx.Client(transport=transport)
    )
    llm._aclient = friendli.AsyncFriendli(
        token="test-token", async_client=httpx.AsyncClient(transport=transport)
    )
    return llm


MESSAGES = [
    ChatMessage(role=MessageRole.SYSTEM, content="Be brief."),
    ChatMessage(role=MessageRole.USER, content="Say hello"),
]


def test_llm_class():
    names_of_base_classes = [b.__name__ for b in Friendli.__mro__]
    assert BaseLLM.__name__ in names_of_base_classes


def test_init_builds_new_sdk_clients():
    llm = Friendli(friendli_token="test-token")
    assert isinstance(llm._client, friendli.SyncFriendli)
    assert isinstance(llm._aclient, friendli.AsyncFriendli)
    assert llm.metadata.is_chat_model
    assert llm.metadata.context_window == 32768
    assert llm.metadata.num_output == 256


def test_token_from_env(monkeypatch: pytest.MonkeyPatch, api: FakeFriendliAPI):
    monkeypatch.setenv("FRIENDLI_TOKEN", "env-token")
    llm = Friendli()
    llm._client = friendli.SyncFriendli(
        client=httpx.Client(transport=httpx.MockTransport(api))
    )
    llm.complete("hi")
    assert api.requests[-1]["auth"] == "Bearer env-token"


def test_chat(llm: Friendli, api: FakeFriendliAPI):
    resp = llm.chat(MESSAGES, top_p=0.5)
    assert resp.message.role == MessageRole.ASSISTANT
    assert resp.message.content == "Hello there"
    assert resp.additional_kwargs["usage"]["total_tokens"] == 5
    assert resp.raw["id"] == "chat-1"

    req = api.requests[-1]
    assert req["path"] == CHAT_PATH
    assert req["auth"] == "Bearer test-token"
    assert req["body"]["model"] == "mixtral-8x7b-instruct-v0-1"
    assert req["body"]["max_tokens"] == 256
    assert req["body"]["temperature"] == 0.1
    assert req["body"]["top_p"] == 0.5
    assert req["body"]["stream"] is False
    assert req["body"]["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Say hello"},
    ]


def test_stream_chat(llm: Friendli, api: FakeFriendliAPI):
    chunks = list(llm.stream_chat(MESSAGES))
    assert [c.delta for c in chunks] == ["Good", " day", "", ""]
    assert chunks[-1].message.content == "Good day"
    assert api.requests[-1]["body"]["stream"] is True


def test_complete(llm: Friendli, api: FakeFriendliAPI):
    resp = llm.complete("Say hello")
    assert resp.text == "Hello there"
    assert resp.additional_kwargs["usage"]["prompt_tokens"] == 3
    assert resp.raw["id"] == "cmpl-1"

    req = api.requests[-1]
    assert req["path"] == COMPLETIONS_PATH
    assert req["body"]["prompt"] == "Say hello"
    assert req["body"]["model"] == "mixtral-8x7b-instruct-v0-1"
    assert req["body"]["max_tokens"] == 256
    assert req["body"]["stream"] is False


def test_stream_complete(llm: Friendli, api: FakeFriendliAPI):
    chunks = list(llm.stream_complete("Say hello"))
    assert [c.delta for c in chunks] == ["Good", " day"]
    assert chunks[-1].text == "Good day"
    assert api.requests[-1]["body"]["stream"] is True


def test_achat(llm: Friendli):
    resp = asyncio.run(llm.achat(MESSAGES))
    assert resp.message.content == "Hello there"
    assert resp.additional_kwargs["usage"]["completion_tokens"] == 2


def test_acomplete(llm: Friendli):
    resp = asyncio.run(llm.acomplete("Say hello"))
    assert resp.text == "Hello there"


def test_astream_chat(llm: Friendli):
    async def run() -> List[Any]:
        gen = await llm.astream_chat(MESSAGES)
        return [c async for c in gen]

    chunks = asyncio.run(run())
    assert chunks[-1].message.content == "Good day"
    assert "".join(c.delta for c in chunks) == "Good day"


def test_astream_complete(llm: Friendli):
    async def run() -> List[Any]:
        gen = await llm.astream_complete("Say hello")
        return [c async for c in gen]

    chunks = asyncio.run(run())
    assert chunks[-1].text == "Good day"
    assert [c.delta for c in chunks] == ["Good", " day"]


def test_metadata_known_model() -> None:
    llm = Friendli(model="llama-2-13b-chat", friendli_token="test-token")
    assert llm.metadata.context_window == 4096


def test_metadata_unknown_model_uses_default() -> None:
    llm = Friendli(model="meta-llama-3.1-8b-instruct", friendli_token="test-token")
    assert llm.metadata.context_window == DEFAULT_CONTEXT_WINDOW
    assert llm.metadata.model_name == "meta-llama-3.1-8b-instruct"


def test_metadata_context_window_override() -> None:
    llm = Friendli(
        model="meta-llama-3.1-8b-instruct",
        friendli_token="test-token",
        context_window=131072,
    )
    assert llm.metadata.context_window == 131072

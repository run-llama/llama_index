"""
Run the LLM through a real anthropic SDK client against a local HTTP server.

A mocked client accepts any keyword argument, so it cannot catch arguments
that the installed SDK's methods reject, and it cannot show what reaches the
request body.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict, Iterator, List, Tuple

import pytest
from llama_index.core.base.llms.types import ChatMessage
from llama_index.core.bridge.pydantic import BaseModel
from llama_index.core.constants import DEFAULT_TEMPERATURE
from llama_index.core.prompts import PromptTemplate
from llama_index.core.tools import FunctionTool
from llama_index.llms.anthropic import Anthropic

MODEL = "claude-sonnet-4-6"
# JSON, so that the same reply also parses as a structured output.
REPLY_TEXT = '{"greeting": "hello"}'
CANNED_REPLY = {
    "id": "msg_test",
    "type": "message",
    "role": "assistant",
    "model": MODEL,
    "content": [{"type": "text", "text": REPLY_TEXT}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 1, "output_tokens": 1},
}
# The same reply as server-sent events, for requests with `stream: true`.
CANNED_EVENTS: List[Dict[str, Any]] = [
    {"type": "message_start", "message": {**CANNED_REPLY, "content": []}},
    {
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "text", "text": ""},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": REPLY_TEXT},
    },
    {"type": "content_block_stop", "index": 0},
    {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        "usage": {"output_tokens": 1},
    },
    {"type": "message_stop"},
]
MESSAGES = [ChatMessage(role="user", content="hi")]
SAMPLING_PARAMS = {"temperature": 0.1, "top_p": 0.9, "top_k": 5}


@pytest.fixture()
def messages_server() -> Iterator[Tuple[str, List[Dict[str, Any]]]]:
    """Serve a canned Messages reply; yield the base URL and received bodies."""
    requests: List[Dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers["Content-Length"])
            request = json.loads(self.rfile.read(length))
            requests.append(request)
            if request.get("stream"):
                content_type = "text/event-stream"
                body = "".join(
                    f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
                    for event in CANNED_EVENTS
                ).encode()
            else:
                content_type = "application/json"
                body = json.dumps(CANNED_REPLY).encode()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: Any) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def _llm(base_url: str, **kwargs: Any) -> Anthropic:
    return Anthropic(
        model=MODEL, api_key="test", base_url=base_url, max_retries=0, **kwargs
    )


def _sent_sampling_params(request: Dict[str, Any]) -> Dict[str, Any]:
    return {k: request[k] for k in SAMPLING_PARAMS if k in request}


def test_chat_sends_sampling_params(messages_server) -> None:
    base_url, requests = messages_server
    llm = _llm(base_url, additional_kwargs={"top_k": 5})

    response = llm.chat(MESSAGES, top_p=0.9)

    assert response.message.content == REPLY_TEXT
    assert _sent_sampling_params(requests[0]) == SAMPLING_PARAMS


async def test_achat_sends_sampling_params(messages_server) -> None:
    base_url, requests = messages_server
    llm = _llm(base_url, additional_kwargs={"top_k": 5})

    response = await llm.achat(MESSAGES, top_p=0.9)

    assert response.message.content == REPLY_TEXT
    assert _sent_sampling_params(requests[0]) == SAMPLING_PARAMS


def test_stream_chat_sends_sampling_params(messages_server) -> None:
    base_url, requests = messages_server
    llm = _llm(base_url, additional_kwargs={"top_k": 5})

    chunks = list(llm.stream_chat(MESSAGES, top_p=0.9))

    assert chunks[-1].message.content == REPLY_TEXT
    assert requests[0]["stream"] is True
    assert _sent_sampling_params(requests[0]) == SAMPLING_PARAMS


async def test_astream_chat_sends_sampling_params(messages_server) -> None:
    base_url, requests = messages_server
    llm = _llm(base_url, additional_kwargs={"top_k": 5})

    chunks = [chunk async for chunk in await llm.astream_chat(MESSAGES, top_p=0.9)]

    assert chunks[-1].message.content == REPLY_TEXT
    assert requests[0]["stream"] is True
    assert _sent_sampling_params(requests[0]) == SAMPLING_PARAMS


def test_chat_with_tools_sends_sampling_params(messages_server) -> None:
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    base_url, requests = messages_server
    llm = _llm(base_url, additional_kwargs={"top_k": 5})

    llm.chat_with_tools(
        [FunctionTool.from_defaults(fn=add)], chat_history=MESSAGES, top_p=0.9
    )

    assert [tool["name"] for tool in requests[0]["tools"]] == ["add"]
    assert _sent_sampling_params(requests[0]) == SAMPLING_PARAMS


def test_structured_predict_sends_sampling_params(messages_server) -> None:
    class Greeting(BaseModel):
        greeting: str

    base_url, requests = messages_server

    result = _llm(base_url).structured_predict(
        Greeting, PromptTemplate("Greet {name}."), llm_kwargs=SAMPLING_PARAMS, name="me"
    )

    assert result == Greeting(greeting="hello")
    assert _sent_sampling_params(requests[0]) == SAMPLING_PARAMS


def test_default_instance_sends_default_temperature(messages_server) -> None:
    base_url, requests = messages_server

    _llm(base_url).chat(MESSAGES)

    assert _sent_sampling_params(requests[0]) == {"temperature": DEFAULT_TEMPERATURE}


def test_caller_extra_body_is_merged_and_wins(messages_server) -> None:
    base_url, requests = messages_server
    llm = _llm(base_url, temperature=0.7)

    llm.chat(MESSAGES, top_k=5, extra_body={"temperature": 0.2, "custom": "x"})

    assert _sent_sampling_params(requests[0]) == {"temperature": 0.2, "top_k": 5}
    assert requests[0]["custom"] == "x"

"""
Run the LLM through a real anthropic SDK client against a local HTTP server.

A mocked client accepts any keyword argument, so it cannot catch arguments
that the installed SDK's `messages.create` rejects.
"""

import inspect
import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict, Iterator, List, Tuple

import anthropic
import pytest
from llama_index.core.base.llms.types import ChatMessage
from llama_index.llms.anthropic import Anthropic

MODEL = "claude-sonnet-4-6"
CANNED_REPLY = {
    "id": "msg_test",
    "type": "message",
    "role": "assistant",
    "model": MODEL,
    "content": [{"type": "text", "text": "hello"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 1, "output_tokens": 1},
}
MESSAGES = [ChatMessage(role="user", content="hi")]
WARNING_TEXT = "no longer accepts"
# anthropic<1.0 accepts the sampling params and must keep sending them.
SDK_ACCEPTS_SAMPLING_PARAMS = (
    "temperature" in inspect.signature(anthropic.resources.Messages.create).parameters
)


@pytest.fixture()
def messages_server() -> Iterator[Tuple[str, List[Dict[str, Any]]]]:
    """Serve a canned Messages reply; yield the base URL and received bodies."""
    requests: List[Dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers["Content-Length"])
            requests.append(json.loads(self.rfile.read(length)))
            body = json.dumps(CANNED_REPLY).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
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
    return {k: request[k] for k in ("temperature", "top_p", "top_k") if k in request}


EXPECTED_SENT = (
    {"temperature": 0.1, "top_p": 0.9, "top_k": 5}
    if SDK_ACCEPTS_SAMPLING_PARAMS
    else {}
)


def test_chat_with_sampling_params_reaches_the_api(messages_server) -> None:
    base_url, requests = messages_server
    llm = _llm(base_url, additional_kwargs={"top_k": 5})

    response = llm.chat(MESSAGES, top_p=0.9)

    assert response.message.content == "hello"
    assert _sent_sampling_params(requests[0]) == EXPECTED_SENT


async def test_achat_with_sampling_params_reaches_the_api(messages_server) -> None:
    base_url, requests = messages_server
    llm = _llm(base_url, additional_kwargs={"top_k": 5})

    response = await llm.achat(MESSAGES, top_p=0.9)

    assert response.message.content == "hello"
    assert _sent_sampling_params(requests[0]) == EXPECTED_SENT


@pytest.mark.parametrize(
    ("init_kwargs", "call_kwargs", "dropped"),
    [
        ({"temperature": 0.7}, {}, "temperature"),
        ({"additional_kwargs": {"top_k": 5}}, {}, "top_k"),
        ({}, {"top_p": 0.9}, "top_p"),
    ],
)
def test_dropping_a_user_set_sampling_param_warns_once(
    messages_server, caplog, init_kwargs, call_kwargs, dropped
) -> None:
    base_url, _ = messages_server
    llm = _llm(base_url, **init_kwargs)

    with caplog.at_level(logging.WARNING, logger="llama_index.llms.anthropic.base"):
        llm.chat(MESSAGES, **call_kwargs)
        llm.chat(MESSAGES, **call_kwargs)

    warnings = [r.getMessage() for r in caplog.records if WARNING_TEXT in r.message]
    if SDK_ACCEPTS_SAMPLING_PARAMS:
        assert warnings == []
    else:
        assert len(warnings) == 1
        assert dropped in warnings[0]


@pytest.mark.parametrize(
    "init_kwargs",
    [{}, {"thinking_dict": {"type": "enabled", "budget_tokens": 1024}}],
)
def test_default_sampling_params_do_not_warn(
    messages_server, caplog, init_kwargs
) -> None:
    base_url, _ = messages_server
    llm = _llm(base_url, max_tokens=2048, **init_kwargs)

    with caplog.at_level(logging.WARNING, logger="llama_index.llms.anthropic.base"):
        llm.chat(MESSAGES)

    assert WARNING_TEXT not in caplog.text

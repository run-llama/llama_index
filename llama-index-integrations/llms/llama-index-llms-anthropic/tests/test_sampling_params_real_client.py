"""
Run the LLM through a real anthropic SDK client against a local HTTP server.

A mocked client accepts any keyword argument, so it cannot catch arguments
that the installed SDK's methods reject, and it cannot show what reaches the
request body. The server rejects what the API rejects: a sampling parameter
on API version 2026-10-21, which anthropic>=2.0 sends by default.
"""

import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Awaitable, Callable, Dict, Iterator, List, Tuple

import anthropic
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
SAMPLING_PARAMS = {"temperature": 0.3, "top_p": 0.9, "top_k": 5}
OLD_API_VERSION = "2023-06-01"
NEW_API_VERSION = "2026-10-21"
# anthropic>=2.0 sends the new API version unless the caller overrides it.
SDK_SENDS_NEW_API_VERSION = int(anthropic.__version__.split(".")[0]) >= 2
LOGGER_NAME = "llama_index.llms.anthropic.base"


@pytest.fixture()
def messages_server() -> Iterator[Tuple[str, List[Dict[str, Any]]]]:
    """Serve a canned Messages reply; yield the base URL and received bodies."""
    requests: List[Dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers["Content-Length"])
            request = json.loads(self.rfile.read(length))
            requests.append(request)
            # Bedrock and Vertex clients send the version in the body, with a
            # platform prefix before anthropic 2.0 ("bedrock-2023-05-31").
            api_version = request.get(
                "anthropic_version", self.headers["anthropic-version"]
            )
            status = 200
            if api_version[-10:] >= NEW_API_VERSION and _sent_sampling_params(request):
                status = 400
                content_type = "application/json"
                error = {
                    "type": "invalid_request_error",
                    "message": "sampling parameters are not supported",
                }
                body = json.dumps({"type": "error", "error": error}).encode()
            elif request.get("stream"):
                content_type = "text/event-stream"
                body = "".join(
                    f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
                    for event in CANNED_EVENTS
                ).encode()
            else:
                content_type = "application/json"
                body = json.dumps(CANNED_REPLY).encode()
            self.send_response(status)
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


def _expected_sampling_params(
    params: Dict[str, Any], new_api_version: bool = SDK_SENDS_NEW_API_VERSION
) -> Dict[str, Any]:
    return {} if new_api_version else params


def _warnings(caplog: pytest.LogCaptureFixture) -> List[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == LOGGER_NAME and record.levelno == logging.WARNING
    ]


def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


# Each returns the reply text, so that one test body covers the five methods.
async def _chat(llm: Anthropic, **kwargs: Any) -> Any:
    return llm.chat(MESSAGES, **kwargs).message.content


async def _achat(llm: Anthropic, **kwargs: Any) -> Any:
    return (await llm.achat(MESSAGES, **kwargs)).message.content


async def _stream_chat(llm: Anthropic, **kwargs: Any) -> Any:
    return list(llm.stream_chat(MESSAGES, **kwargs))[-1].message.content


async def _astream_chat(llm: Anthropic, **kwargs: Any) -> Any:
    chunks = [chunk async for chunk in await llm.astream_chat(MESSAGES, **kwargs)]
    return chunks[-1].message.content


async def _chat_with_tools(llm: Anthropic, **kwargs: Any) -> Any:
    tools = [FunctionTool.from_defaults(fn=add)]
    return llm.chat_with_tools(tools, chat_history=MESSAGES, **kwargs).message.content


CHAT_METHODS = [_chat, _achat, _stream_chat, _astream_chat, _chat_with_tools]


@pytest.mark.parametrize("call", CHAT_METHODS)
async def test_chat_methods_send_sampling_params_the_api_version_accepts(
    call: Callable[..., Awaitable[Any]], messages_server
) -> None:
    base_url, requests = messages_server
    llm = _llm(base_url, temperature=0.3, additional_kwargs={"top_k": 5})

    reply = await call(llm, top_p=0.9)

    assert reply == REPLY_TEXT
    assert _sent_sampling_params(requests[0]) == _expected_sampling_params(
        SAMPLING_PARAMS
    )


class Greeting(BaseModel):
    greeting: str


async def _structured_predict(llm: Anthropic, *args: Any, **kwargs: Any) -> Any:
    return llm.structured_predict(*args, **kwargs)


async def _astructured_predict(llm: Anthropic, *args: Any, **kwargs: Any) -> Any:
    return await llm.astructured_predict(*args, **kwargs)


async def _stream_structured_predict(llm: Anthropic, *args: Any, **kwargs: Any) -> Any:
    return list(llm.stream_structured_predict(*args, **kwargs))[-1]


async def _astream_structured_predict(llm: Anthropic, *args: Any, **kwargs: Any) -> Any:
    stream = await llm.astream_structured_predict(*args, **kwargs)
    return [item async for item in stream][-1]


@pytest.mark.parametrize(
    "call",
    [
        _structured_predict,
        _astructured_predict,
        _stream_structured_predict,
        _astream_structured_predict,
    ],
)
async def test_structured_predict_sends_sampling_params_the_api_version_accepts(
    call: Callable[..., Awaitable[Any]], messages_server
) -> None:
    base_url, requests = messages_server

    result = await call(
        _llm(base_url),
        Greeting,
        PromptTemplate("Greet {name}."),
        llm_kwargs=SAMPLING_PARAMS,
        name="me",
    )

    assert result == Greeting(greeting="hello")
    assert _sent_sampling_params(requests[0]) == _expected_sampling_params(
        SAMPLING_PARAMS
    )


def test_default_temperature_is_sent_only_on_old_api_version_and_never_warns(
    messages_server, caplog: pytest.LogCaptureFixture
) -> None:
    base_url, requests = messages_server

    _llm(base_url).chat(MESSAGES)

    assert _sent_sampling_params(requests[0]) == _expected_sampling_params(
        {"temperature": DEFAULT_TEMPERATURE}
    )
    assert _warnings(caplog) == []


def test_dropping_user_set_params_logs_one_warning(
    messages_server, caplog: pytest.LogCaptureFixture
) -> None:
    base_url, _ = messages_server
    llm = _llm(
        base_url,
        temperature=0.3,
        default_headers={"anthropic-version": NEW_API_VERSION},
    )

    llm.chat(MESSAGES, top_k=5)

    (warning,) = _warnings(caplog)
    assert NEW_API_VERSION in warning
    assert "'temperature': 0.3" in warning
    assert "'top_k': 5" in warning


@pytest.mark.parametrize("api_version", [OLD_API_VERSION, NEW_API_VERSION])
def test_api_version_header_set_by_user_decides(
    api_version: str, messages_server
) -> None:
    base_url, requests = messages_server
    llm = _llm(
        base_url, temperature=0.3, default_headers={"anthropic-version": api_version}
    )

    llm.chat(MESSAGES)

    assert _sent_sampling_params(requests[0]) == _expected_sampling_params(
        {"temperature": 0.3}, new_api_version=api_version == NEW_API_VERSION
    )


def test_api_version_header_of_one_request_decides(messages_server) -> None:
    base_url, requests = messages_server
    old = {"anthropic-version": OLD_API_VERSION}
    new = {"anthropic-version": NEW_API_VERSION}
    llm = _llm(base_url, temperature=0.3, default_headers=new)

    llm.chat(MESSAGES, extra_headers=old)

    assert _sent_sampling_params(requests[0]) == {"temperature": 0.3}


def test_bedrock_client_follows_api_version_in_body(messages_server) -> None:
    base_url, requests = messages_server
    llm = Anthropic(
        model=MODEL,
        temperature=0.3,
        max_retries=0,
        aws_region="us-east-1",
        aws_access_key_id="test",
        aws_secret_access_key="test",
    )
    # Before any call, so that nothing leaves this machine.
    llm._client.base_url = base_url

    llm.chat(MESSAGES)
    llm.chat(MESSAGES, extra_body={"anthropic_version": "bedrock-2023-05-31"})

    assert _sent_sampling_params(requests[0]) == _expected_sampling_params(
        {"temperature": 0.3}
    )
    assert _sent_sampling_params(requests[1]) == {"temperature": 0.3}


@pytest.mark.skipif(
    SDK_SENDS_NEW_API_VERSION,
    reason="the new API version rejects sampling params, also from extra_body",
)
def test_caller_extra_body_is_merged_and_wins(messages_server) -> None:
    base_url, requests = messages_server
    llm = _llm(base_url, temperature=0.7)

    llm.chat(MESSAGES, top_k=5, extra_body={"temperature": 0.2, "custom": "x"})

    assert _sent_sampling_params(requests[0]) == {"temperature": 0.2, "top_k": 5}
    assert requests[0]["custom"] == "x"

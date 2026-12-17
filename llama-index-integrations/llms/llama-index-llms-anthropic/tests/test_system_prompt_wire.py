"""
Check the request body the anthropic SDK sends for each LLM entry point.

A real SDK client talks to a local HTTP server, so the assertions hold for
any way of leaving `system` out of the request.
"""

import inspect
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict, Iterator, List, Tuple

import pytest
from llama_index.core.base.llms.types import ChatMessage
from llama_index.core.prompts import ChatPromptTemplate
from llama_index.llms.anthropic import Anthropic
from pydantic import BaseModel

# In ANTHROPIC_NO_TEMP_MODELS: anthropic>=1.0 rejects the `temperature` kwarg the chat paths add for other models.
MODEL = "claude-opus-5"
# The reply text is JSON so that structured predict can parse it into `Note`.
REPLY_TEXT = '{"content": "note"}'
REPLY = {
    "id": "msg_test",
    "type": "message",
    "role": "assistant",
    "model": MODEL,
    "content": [{"type": "text", "text": REPLY_TEXT}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 1, "output_tokens": 1},
}
STREAM_EVENTS = [
    {"type": "message_start", "message": {**REPLY, "content": [], "stop_reason": None}},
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
USER = ChatMessage(role="user", content="Write a note.")
SYSTEM = ChatMessage(role="system", content="Be brief.")


class Note(BaseModel):
    content: str


@pytest.fixture()
def messages_server() -> Iterator[Tuple[str, List[Dict[str, Any]]]]:
    """Serve a canned Messages reply; yield the base URL and received bodies."""
    bodies: List[Dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            bodies.append(request)
            if request.get("stream"):
                content_type = "text/event-stream"
                payload = "".join(
                    f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
                    for event in STREAM_EVENTS
                ).encode()
            else:
                content_type = "application/json"
                payload = json.dumps(REPLY).encode()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args: Any) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    # A short poll interval keeps `shutdown()` from waiting the default 0.5s.
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", bodies
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


async def _run_to_completion(result: Any) -> None:
    """Await a coroutine and drain a sync or async stream, so the request is sent."""
    if inspect.isawaitable(result):
        result = await result
    if hasattr(result, "__aiter__"):
        async for _ in result:
            pass
    elif inspect.isgenerator(result):
        for _ in result:
            pass


@pytest.mark.parametrize(
    "method",
    [
        "chat",
        "stream_chat",
        "achat",
        "astream_chat",
        "structured_predict",
        "astructured_predict",
        "stream_structured_predict",
        "astream_structured_predict",
    ],
)
@pytest.mark.parametrize(
    ("messages", "expected_system"),
    [([USER], None), ([SYSTEM, USER], "Be brief.")],
    ids=["no_system_message", "system_message"],
)
async def test_system_is_sent_only_when_there_is_a_system_message(
    messages_server, method, messages, expected_system
) -> None:
    base_url, bodies = messages_server
    llm = Anthropic(model=MODEL, api_key="test", base_url=base_url, max_retries=0)
    args = (
        (Note, ChatPromptTemplate(messages)) if "structured" in method else (messages,)
    )

    await _run_to_completion(getattr(llm, method)(*args))

    (body,) = bodies
    if expected_system is None:
        assert "system" not in body
    else:
        assert body["system"] == expected_system

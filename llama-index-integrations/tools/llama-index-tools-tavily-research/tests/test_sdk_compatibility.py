import json
from contextlib import contextmanager
from typing import Dict, Iterator, Optional
from unittest.mock import Mock, patch
from urllib.parse import urlsplit

import pytest
from requests import Response, Session

from llama_index.core.schema import Document
from llama_index.tools.tavily_research import TavilyToolSpec


@contextmanager
def tavily_response(result: Dict[str, object]) -> Iterator[Mock]:
    response = Response()
    response.status_code = 200
    response._content = json.dumps({"results": [result]}).encode()
    offline = AssertionError("unexpected network access")
    with (
        patch("socket.getaddrinfo", side_effect=offline),
        patch("socket.socket.connect", side_effect=offline),
        patch.object(Session, "send", return_value=response) as send,
    ):
        yield send


def request_body(send: Mock, path: str) -> Dict[str, object]:
    send.assert_called_once()
    request = send.call_args.args[0]
    assert request.method == "POST"
    assert urlsplit(request.url).path == path
    return json.loads(request.body)


@pytest.mark.parametrize(
    ("options", "expected_limit"),
    [({}, 6), ({"max_results": 2}, 2), ({"max_results": None}, None)],
)
def test_search_request(
    options: Dict[str, Optional[int]], expected_limit: Optional[int]
) -> None:
    url = "https://example.org/article"
    with tavily_response({"url": url, "content": "Search result"}) as send:
        tools = {
            tool.metadata.name: tool
            for tool in TavilyToolSpec("test-key").to_tool_list()
        }
        (doc,) = tools["search"].call(query="my query", **options).raw_output

    body = request_body(send, "/search")
    assert body["query"] == "my query"
    assert body["search_depth"] == "advanced"
    # SDK versions may omit an unset limit or serialize it as null.
    assert body.get("max_results") == expected_limit
    assert isinstance(doc, Document)
    assert doc.text == "Search result"
    assert doc.metadata == {"url": url}


@pytest.mark.parametrize(
    "options",
    [
        {},
        {
            "include_images": True,
            "include_favicon": True,
            "extract_depth": "advanced",
            "format": "text",
        },
    ],
)
def test_extract_request(options: Dict[str, object]) -> None:
    urls = ["https://example.org/first", "https://example.org/second"]
    metadata = {
        "url": urls[0],
        "favicon": urls[0] + "/icon",
        "images": [urls[0] + "/image"],
    }
    with tavily_response({**metadata, "raw_content": "Full article"}) as send:
        tools = {
            tool.metadata.name: tool
            for tool in TavilyToolSpec("test-key").to_tool_list()
        }
        (doc,) = tools["extract"].call(urls=urls, **options).raw_output

    body = request_body(send, "/extract")
    expected = {
        "urls": urls,
        "include_images": False,
        "include_favicon": False,
        "extract_depth": "basic",
        "format": "markdown",
        **options,
    }
    assert {key: body[key] for key in expected} == expected
    assert isinstance(doc, Document)
    assert doc.text == "Full article"
    assert doc.metadata == metadata

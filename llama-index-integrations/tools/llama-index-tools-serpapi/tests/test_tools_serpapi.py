import logging
import traceback
from urllib.parse import quote_plus

import httpx
import pytest
from llama_index.core.schema import Document
from llama_index.core.tools.tool_spec.base import BaseToolSpec

from llama_index.tools.serpapi import SerpApiToolSpec

TEST_TOKEN = "mock-token/+?"


@pytest.fixture
def mock_transport(monkeypatch):
    def install(handler):
        monkeypatch.setattr(
            httpx, "HTTPTransport", lambda **_: httpx.MockTransport(handler)
        )

    return install


def test_class():
    assert issubclass(SerpApiToolSpec, BaseToolSpec)


def test_missing_api_key(monkeypatch):
    monkeypatch.delenv("SERPAPI_API_KEY", raising=False)

    with pytest.raises(ValueError, match="SERPAPI_API_KEY"):
        SerpApiToolSpec()


def test_search_tool_maps_and_limits_documents(mock_transport, caplog):
    def search(request):
        assert request.method == "GET"
        assert request.url.scheme == "https"
        assert request.url.host == "serpapi.com"
        assert request.url.path == "/search"
        assert request.url.params["q"] == "test query"
        assert request.url.params["engine"] == "google"
        assert request.url.params["source"] == "llama-index"
        return httpx.Response(
            200,
            json={
                "organic_results": [
                    {
                        "position": 1,
                        "title": "Example",
                        "snippet": "Example snippet",
                        "link": "https://example.com/first",
                    },
                    {
                        "position": 2,
                        "title": "Title without snippet",
                        "link": "https://example.com/second",
                    },
                    {"position": 3, "title": "Beyond the requested limit"},
                ]
            },
        )

    mock_transport(search)
    (tool,) = SerpApiToolSpec(api_key=TEST_TOKEN).to_tool_list()
    assert tool.metadata.name == "search"

    with caplog.at_level(logging.INFO, logger="httpx"):
        documents = tool.call(query="test query", num_results=2).raw_output

    assert quote_plus(TEST_TOKEN) not in caplog.text
    assert TEST_TOKEN not in caplog.text
    assert len(documents) == 2
    assert all(isinstance(document, Document) for document in documents)
    assert documents[0].text == "Example snippet"
    assert documents[0].metadata == {
        "url": "https://example.com/first",
        "title": "Example",
        "position": 1,
        "engine": "google",
    }
    assert documents[1].text == "Title without snippet"


def test_custom_engine_and_extra_params(mock_transport, monkeypatch):
    def search(request):
        assert request.url.host == "example.com"
        assert request.url.params["engine"] == "bing"
        assert request.url.params["hl"] == "fr"
        assert request.url.params["source"] == "llama-index"
        assert request.url.params.get_list("api_key") == [TEST_TOKEN]
        return httpx.Response(200, json={"organic_results": [{"title": "Result"}]})

    mock_transport(search)
    monkeypatch.setenv("SERPAPI_API_KEY", TEST_TOKEN)
    tool = SerpApiToolSpec(engine="duckduckgo", base_url="https://example.com/search")
    (document,) = tool.search(
        "test query", engine="bing", hl="fr", api_key="ignored", source="ignored"
    )

    assert document.metadata["engine"] == "bing"


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"error": "Google hasn't returned any results for this query."},
    ],
)
def test_empty_results(mock_transport, payload):
    mock_transport(lambda request: httpx.Response(200, json=payload))

    assert SerpApiToolSpec(api_key=TEST_TOKEN).search("test query") == []


@pytest.mark.parametrize("status", [401, 429, 200, None])
def test_search_errors_do_not_expose_credentials(mock_transport, status, caplog):
    def search(request):
        if status is None:
            raise httpx.ConnectError(f"Couldn't reach {request.url}", request=request)
        return httpx.Response(status, json={"error": f"Rejected {request.url}"})

    mock_transport(search)
    message = f"HTTP {status}" if status in (401, 429) else "SerpApi"
    with (
        caplog.at_level(logging.INFO, logger="httpx"),
        pytest.raises(RuntimeError, match=message) as exc,
    ):
        SerpApiToolSpec(api_key=TEST_TOKEN).search("test query")

    trace = "".join(
        traceback.TracebackException.from_exception(
            exc.value, capture_locals=True
        ).format()
    )
    assert quote_plus(TEST_TOKEN) not in trace
    assert TEST_TOKEN not in trace
    assert quote_plus(TEST_TOKEN) not in caplog.text
    assert TEST_TOKEN not in caplog.text

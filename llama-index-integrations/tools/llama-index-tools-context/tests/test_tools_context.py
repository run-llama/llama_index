from unittest.mock import MagicMock, patch

import pytest
from llama_index.core.tools.tool_spec.base import BaseToolSpec

from llama_index.tools.context import ContextToolSpec


def test_class() -> None:
    names_of_base_classes = [b.__name__ for b in ContextToolSpec.__mro__]
    assert BaseToolSpec.__name__ in names_of_base_classes


def test_missing_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CONTEXT_API_KEY", raising=False)
    with pytest.raises(ValueError, match="Context API key is required"):
        ContextToolSpec()


def test_search_maps_results() -> None:
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "results": [
            {
                "title": "Context Docs",
                "url": "https://context.dev/docs",
                "snippet": "Search API for AI agents.",
                "publishedDate": "2026-12-01",
            }
        ]
    }
    mock_resp.raise_for_status.return_value = None

    with patch("llama_index.tools.context.base.httpx.post", return_value=mock_resp) as post:
        spec = ContextToolSpec(api_key="ctx-test-key")
        docs = spec.search("context.dev", num_results=3, include_domains=["context.dev"])

    post.assert_called_once()
    args, kwargs = post.call_args
    assert args[0] == "https://api.context.dev/v1/search"
    assert kwargs["headers"]["X-API-Key"] == "ctx-test-key"
    assert kwargs["json"] == {
        "query": "context.dev",
        "numResults": 3,
        "includeDomains": ["context.dev"],
    }
    assert len(docs) == 1
    assert docs[0].text == "Search API for AI agents."
    assert docs[0].metadata == {
        "title": "Context Docs",
        "url": "https://context.dev/docs",
        "published_date": "2026-12-01",
    }


def test_scrape_maps_document() -> None:
    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "title": "Example Page",
        "url": "https://example.com",
        "markdown": "# Hello\nWorld",
    }
    mock_resp.raise_for_status.return_value = None

    with patch("llama_index.tools.context.base.httpx.post", return_value=mock_resp) as post:
        spec = ContextToolSpec(api_key="ctx-test-key")
        docs = spec.scrape("https://example.com")

    post.assert_called_once()
    args, kwargs = post.call_args
    assert args[0] == "https://api.context.dev/v1/web/scrape"
    assert kwargs["json"] == {"url": "https://example.com", "format": "markdown"}
    assert len(docs) == 1
    assert docs[0].text == "# Hello\nWorld"
    assert docs[0].metadata == {"url": "https://example.com", "title": "Example Page"}

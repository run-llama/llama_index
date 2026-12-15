import os
from unittest.mock import Mock, patch

import pytest

from llama_index.core.schema import Document
from llama_index.core.tools.tool_spec.base import BaseToolSpec
from llama_index.tools.seltz import SeltzToolSpec
from seltz import FetchStatus


def test_class():
    names_of_base_classes = [b.__name__ for b in SeltzToolSpec.__mro__]
    assert BaseToolSpec.__name__ in names_of_base_classes


def test_spec_functions():
    assert SeltzToolSpec.spec_functions == ["search", "fetch", "answer"]


@patch("llama_index.tools.seltz.base.Seltz")
def test_init(mock_seltz):
    tool = SeltzToolSpec(api_key="test-key")
    mock_seltz.assert_called_once_with(api_key="test-key")
    assert tool.client == mock_seltz.return_value


@patch("llama_index.tools.seltz.base.Seltz")
def test_search(mock_seltz):
    mock_doc1 = Mock()
    mock_doc1.content = "Result content 1"
    mock_doc1.url = "https://example1.com"

    mock_doc2 = Mock()
    mock_doc2.content = "Result content 2"
    mock_doc2.url = "https://example2.com"

    mock_response = Mock()
    mock_response.documents = [mock_doc1, mock_doc2]

    mock_client = Mock()
    mock_client.search.return_value = mock_response
    mock_seltz.return_value = mock_client

    tool = SeltzToolSpec(api_key="test-key")
    results = tool.search("test query", max_documents=5)

    mock_client.search.assert_called_once_with("test query", max_results=5)

    assert len(results) == 2
    assert all(isinstance(doc, Document) for doc in results)
    assert results[0].text == "Result content 1"
    assert results[0].metadata["url"] == "https://example1.com"
    assert results[1].text == "Result content 2"
    assert results[1].metadata["url"] == "https://example2.com"


@patch("llama_index.tools.seltz.base.Seltz")
def test_search_default_max_documents(mock_seltz):
    mock_response = Mock()
    mock_response.documents = []

    mock_client = Mock()
    mock_client.search.return_value = mock_response
    mock_seltz.return_value = mock_client

    tool = SeltzToolSpec(api_key="test-key")
    tool.search("test query")

    mock_client.search.assert_called_once_with("test query", max_results=10)


@patch("llama_index.tools.seltz.base.Seltz")
def test_search_empty_results(mock_seltz):
    mock_response = Mock()
    mock_response.documents = []

    mock_client = Mock()
    mock_client.search.return_value = mock_response
    mock_seltz.return_value = mock_client

    tool = SeltzToolSpec(api_key="test-key")
    results = tool.search("no results query")

    assert results == []


@patch("llama_index.tools.seltz.base.Seltz")
def test_fetch(mock_seltz):
    ok_result = Mock()
    ok_result.status = FetchStatus.FETCH_STATUS_OK
    ok_result.markdown = "# Page 1"
    ok_result.requested_url = "https://example1.com"

    error_result = Mock()
    error_result.status = FetchStatus.FETCH_STATUS_ERROR
    error_result.markdown = ""
    error_result.requested_url = "https://example2.com"

    mock_response = Mock()
    mock_response.results = [ok_result, error_result]

    mock_client = Mock()
    mock_client.fetch.return_value = mock_response
    mock_seltz.return_value = mock_client

    tool = SeltzToolSpec(api_key="test-key")
    results = tool.fetch(["https://example1.com", "https://example2.com"])

    mock_client.fetch.assert_called_once_with(
        ["https://example1.com", "https://example2.com"]
    )

    assert len(results) == 1
    assert isinstance(results[0], Document)
    assert results[0].text == "# Page 1"
    assert results[0].metadata["url"] == "https://example1.com"


@patch("llama_index.tools.seltz.base.Seltz")
def test_answer(mock_seltz):
    citation1 = Mock()
    citation1.url = "https://example1.com"
    citation2 = Mock()
    citation2.url = "https://example2.com"

    mock_response = Mock()
    mock_response.answer = "LlamaIndex is a framework."
    mock_response.citations = [citation1, citation2]

    mock_client = Mock()
    mock_client.answer.return_value = mock_response
    mock_seltz.return_value = mock_client

    tool = SeltzToolSpec(api_key="test-key")
    result = tool.answer("What is LlamaIndex?")

    mock_client.answer.assert_called_once_with("What is LlamaIndex?")

    assert result == (
        "LlamaIndex is a framework.\n\n"
        "Sources:\n"
        "- https://example1.com\n"
        "- https://example2.com"
    )


@patch("llama_index.tools.seltz.base.Seltz")
def test_answer_without_citations(mock_seltz):
    mock_response = Mock()
    mock_response.answer = "LlamaIndex is a framework."
    mock_response.citations = []

    mock_client = Mock()
    mock_client.answer.return_value = mock_response
    mock_seltz.return_value = mock_client

    tool = SeltzToolSpec(api_key="test-key")

    assert tool.answer("What is LlamaIndex?") == "LlamaIndex is a framework."


# -- Integration tests --
# These tests hit the real Seltz API and require a valid SELTZ_API_KEY
# environment variable. They are skipped by default in CI.


@pytest.mark.skipif(
    not os.environ.get("SELTZ_API_KEY"),
    reason="SELTZ_API_KEY not set",
)
def test_integration_search():
    """Integration test: perform a real search against the Seltz API."""
    tool = SeltzToolSpec(api_key=os.environ["SELTZ_API_KEY"])
    results = tool.search("what is llama index?", max_documents=3)

    assert isinstance(results, list)
    assert len(results) > 0
    assert all(isinstance(doc, Document) for doc in results)
    assert all(doc.text for doc in results)
    assert all(doc.metadata.get("url") for doc in results)


@pytest.mark.skipif(
    not os.environ.get("SELTZ_API_KEY"),
    reason="SELTZ_API_KEY not set",
)
def test_integration_search_returns_documents():
    """Integration test: verify search returns well-formed Document objects."""
    tool = SeltzToolSpec(api_key=os.environ["SELTZ_API_KEY"])
    results = tool.search("artificial intelligence", max_documents=5)

    assert isinstance(results, list)
    assert len(results) > 0
    for doc in results:
        assert isinstance(doc, Document)
        assert doc.text
        assert doc.metadata.get("url")


@pytest.mark.skipif(
    not os.environ.get("SELTZ_API_KEY"),
    reason="SELTZ_API_KEY not set",
)
def test_integration_fetch():
    """Integration test: fetch a real page through the Seltz API."""
    tool = SeltzToolSpec(api_key=os.environ["SELTZ_API_KEY"])
    results = tool.fetch(["https://www.llamaindex.ai/"])

    assert len(results) == 1
    assert isinstance(results[0], Document)
    assert results[0].text
    assert results[0].metadata.get("url") == "https://www.llamaindex.ai/"


@pytest.mark.skipif(
    not os.environ.get("SELTZ_API_KEY"),
    reason="SELTZ_API_KEY not set",
)
def test_integration_answer():
    """Integration test: get a real answer from the Seltz API."""
    tool = SeltzToolSpec(api_key=os.environ["SELTZ_API_KEY"])
    result = tool.answer("What is LlamaIndex?")

    assert isinstance(result, str)
    assert result

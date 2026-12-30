from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from llama_index.core.tools.tool_spec.base import BaseToolSpec
from llama_index.tools.arxiv import ArxivToolSpec


def test_class():
    names_of_base_classes = [b.__name__ for b in ArxivToolSpec.__mro__]
    assert BaseToolSpec.__name__ in names_of_base_classes


def test_arxiv_query_uses_client_results():
    fake_result = SimpleNamespace(
        pdf_url="https://arxiv.org/pdf/2401.00001",
        title="Test Paper",
        summary="Test summary.",
    )
    fake_search = MagicMock()
    fake_client = MagicMock()
    fake_client.results.return_value = [fake_result]

    with (
        patch("arxiv.Search", return_value=fake_search) as mock_search,
        patch("arxiv.Client", return_value=fake_client) as mock_client,
    ):
        docs = ArxivToolSpec(max_results=2).arxiv_query("agents", sort_by="recent")

    mock_search.assert_called_once()
    mock_client.assert_called_once_with()
    fake_client.results.assert_called_once_with(fake_search)
    fake_search.results.assert_not_called()
    assert len(docs) == 1
    assert docs[0].text == "https://arxiv.org/pdf/2401.00001: Test Paper\nTest summary."

from unittest.mock import MagicMock, patch

import pytest

from llama_index.tools.srezai.base import SrezAIToolSpec


@pytest.fixture()
def spec(monkeypatch):
    # Клиент подменяем до конструктора: тест не должен ходить в сеть.
    with patch("srezai.SrezAI") as client_cls:
        client = MagicMock()
        client.search.return_value = {"results": [{"url": "https://example.com"}]}
        client.read_url.return_value = {"markdown": "# Hi"}
        client_cls.return_value = client
        yield SrezAIToolSpec(api_key="test")


def test_tool_list_has_six_tools(spec):
    tools = spec.to_tool_list()
    names = sorted(t.metadata.name for t in tools)
    assert names == sorted(
        ["search", "read_url", "read_urls", "extract", "answer_search", "transcript"]
    )


def test_search_returns_json(spec):
    out = spec.search("news", num=3)
    assert '"https://example.com"' in out
    spec._client.search.assert_called_once_with("news", num=3, time_range="all")


def test_read_url(spec):
    assert "Hi" in spec.read_url("https://example.com", max_chars=1000)

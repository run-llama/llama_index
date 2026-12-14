"""Tests for BrowserUseWebReader."""

import json
from unittest.mock import MagicMock, patch

import httpx
import pytest

from llama_index.readers.web import BrowserUseWebReader
from llama_index.readers.web.browser_use_web import base


@pytest.fixture
def api_requests(monkeypatch):
    """Route the reader's HTTP calls to a mock transport and record them."""
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.method == "POST":
            return httpx.Response(
                201,
                json={"id": "browser-123", "cdpUrl": "wss://cdp.example/?token=t"},
            )
        return httpx.Response(200, json={"id": "browser-123", "status": "stopped"})

    real_client = httpx.Client

    def client_factory(**kwargs):
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(base.httpx, "Client", client_factory)
    return requests


@pytest.fixture
def mock_page():
    page = MagicMock()
    page.content.return_value = "<html><body>Example Domain</body></html>"
    page.inner_text.return_value = "Example Domain"
    page.title.return_value = "Example Domain"
    browser = MagicMock()
    browser.contexts = [MagicMock(pages=[page])]
    playwright = MagicMock()
    playwright.__enter__.return_value.chromium.connect_over_cdp.return_value = browser
    with patch("playwright.sync_api.sync_playwright", return_value=playwright):
        yield page, playwright


def test_requires_api_key(monkeypatch):
    monkeypatch.delenv("BROWSER_USE_API_KEY", raising=False)
    with pytest.raises(ValueError):
        BrowserUseWebReader()


def test_load_data_creates_connects_and_stops(api_requests, mock_page):
    page, playwright = mock_page
    reader = BrowserUseWebReader(api_key="test-key", proxy_country_code="de")

    docs = reader.load_data(urls=["https://example.com"], text_content=True)

    assert len(docs) == 1
    assert docs[0].text == "Example Domain"
    assert docs[0].metadata == {"url": "https://example.com", "title": "Example Domain"}
    page.goto.assert_called_once_with("https://example.com")
    connect = playwright.__enter__.return_value.chromium.connect_over_cdp
    connect.assert_called_once_with("wss://cdp.example/?token=t")

    create, stop = api_requests
    assert create.method == "POST"
    assert str(create.url) == "https://api.browser-use.com/api/v4/browsers"
    assert create.headers["X-Browser-Use-API-Key"] == "test-key"
    assert json.loads(create.content) == {"proxyCountryCode": "de"}
    assert stop.method == "PATCH"
    assert str(stop.url) == "https://api.browser-use.com/api/v4/browsers/browser-123"
    assert json.loads(stop.content) == {"action": "stop"}


def test_browser_is_stopped_when_page_load_fails(api_requests, mock_page):
    page, _ = mock_page
    page.goto.side_effect = RuntimeError("navigation failed")
    reader = BrowserUseWebReader(api_key="test-key")

    with pytest.raises(RuntimeError):
        reader.load_data(urls=["https://example.com"])

    assert [r.method for r in api_requests] == ["POST", "PATCH"]
    browser = mock_page[1].__enter__.return_value.chromium.connect_over_cdp.return_value
    browser.close.assert_called_once()


def test_create_error_includes_api_message(monkeypatch, mock_page):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"detail": "Too many concurrent sessions"})

    real_client = httpx.Client
    monkeypatch.setattr(
        base.httpx,
        "Client",
        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw),
    )
    reader = BrowserUseWebReader(api_key="test-key")

    with pytest.raises(httpx.HTTPStatusError, match="Too many concurrent sessions"):
        reader.load_data(urls=["https://example.com"])

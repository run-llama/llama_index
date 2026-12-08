import json
from unittest.mock import patch

import pytest
import requests

from llama_index.core.readers.base import BaseReader
from llama_index.readers.zendesk import ZendeskReader


def _make_response(status_code: int, payload: dict, url: str = "https://example.zendesk.com") -> requests.Response:
    response = requests.Response()
    response.status_code = status_code
    response._content = json.dumps(payload).encode("utf-8")
    response.url = url
    return response


def test_class():
    names_of_base_classes = [b.__name__ for b in ZendeskReader.__mro__]
    assert BaseReader.__name__ in names_of_base_classes


def test_load_data_multi_page_success():
    page_1 = _make_response(
        200,
        {
            "articles": [
                {
                    "id": 1,
                    "title": "First",
                    "html_url": "https://example.zendesk.com/articles/1",
                    "updated_at": "2026-01-01T00:00:00Z",
                    "body": "<p>Hello <b>world</b></p>",
                }
            ],
            "next_page": "https://example.zendesk.com/api/v2/help_center/en-us/articles?page=2",
        },
    )
    page_2 = _make_response(
        200,
        {
            "articles": [
                {
                    "id": 2,
                    "title": "Second",
                    "html_url": "https://example.zendesk.com/articles/2",
                    "updated_at": "2026-01-02T00:00:00Z",
                    "body": "<p>Page two</p>",
                }
            ],
            "next_page": None,
        },
    )

    reader = ZendeskReader(zendesk_subdomain="example")
    with patch("requests.get", side_effect=[page_1, page_2]) as mock_get:
        docs = reader.load_data()

    assert len(docs) == 2
    assert docs[0].text == "Hello world"
    assert docs[0].extra_info["id"] == 1
    assert docs[1].text == "Page two"
    assert docs[1].extra_info["id"] == 2
    assert mock_get.call_count == 2
    assert mock_get.call_args_list[0].kwargs["timeout"] == 30.0
    assert (
        mock_get.call_args_list[1].args[0]
        == "https://example.zendesk.com/api/v2/help_center/en-us/articles?page=2"
    )
    assert mock_get.call_args_list[1].kwargs["timeout"] == 30.0


def test_load_data_raises_on_429_on_second_page():
    page_1 = _make_response(
        200,
        {
            "articles": [
                {
                    "id": 1,
                    "title": "First",
                    "html_url": "https://example.zendesk.com/articles/1",
                    "updated_at": "2026-01-01T00:00:00Z",
                    "body": "<p>Hello</p>",
                }
            ],
            "next_page": "https://example.zendesk.com/api/v2/help_center/en-us/articles?page=2",
        },
    )
    page_2_rate_limited = _make_response(429, {"error": "RateLimited"})

    reader = ZendeskReader(zendesk_subdomain="example")
    with patch("requests.get", side_effect=[page_1, page_2_rate_limited]):
        with pytest.raises(requests.HTTPError):
            reader.load_data()


def test_get_articles_page_raises_on_500():
    page_1_error = _make_response(500, {"error": "InternalServerError"})

    reader = ZendeskReader(zendesk_subdomain="example")
    with patch("requests.get", return_value=page_1_error):
        with pytest.raises(requests.HTTPError):
            reader.get_articles_page()


def test_get_articles_page_passes_custom_timeout():
    page_1 = _make_response(200, {"articles": [], "next_page": None})

    reader = ZendeskReader(zendesk_subdomain="example", timeout=12.5)
    with patch("requests.get", return_value=page_1) as mock_get:
        result = reader.get_articles_page()

    assert result == {"articles": [], "next_page": None}
    mock_get.assert_called_once_with(
        "https://example.zendesk.com/api/v2/help_center/en-us/articles?per_page=100",
        timeout=12.5,
    )

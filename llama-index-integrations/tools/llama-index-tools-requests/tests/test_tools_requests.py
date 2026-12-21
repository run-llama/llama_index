from unittest.mock import patch

import requests

from llama_index.core.tools.tool_spec.base import BaseToolSpec
from llama_index.tools.requests import RequestsToolSpec, INVALID_URL_PROMPT


def test_class():
    names_of_base_classes = [b.__name__ for b in RequestsToolSpec.__mro__]
    assert BaseToolSpec.__name__ in names_of_base_classes


def test_replace_path_params():
    url = RequestsToolSpec._replace_path_params(
        "https://example.com/a/{a_id}/b/{b_id}/c", {"a_id": 1, "b_id": 2}
    )
    assert url == "https://example.com/a/1/b/2/c"


def test_invalid_url():
    spec = RequestsToolSpec()
    result = spec.get_request(url_template="/hi/there")
    assert result == INVALID_URL_PROMPT


@patch("requests.get")
def test_get(mock_get):
    mock_get.return_value.status_code = 200
    mock_get.return_value.json.return_value = {}

    llamaindex_tool_spec = RequestsToolSpec(domain_headers={}, timeout_seconds=2.2)
    result = llamaindex_tool_spec.get_request(
        "https://example.com/a/{a_id}/b/{b_id}/c",
        path_params={"a_id": "1", "b_id": "2"},
        query_params={"page": "1", "tags": "tag1"},
    )

    mock_get.assert_called_once_with(
        "https://example.com/a/1/b/2/c",
        headers={},
        timeout=2.2,
        params={"page": "1", "tags": "tag1"},
    )


def _response(status_code: int, content: bytes, content_type: str) -> requests.Response:
    response = requests.Response()
    response.status_code = status_code
    response._content = content
    response.headers["Content-Type"] = content_type
    return response


@patch("requests.get")
def test_get_returns_text_for_non_json_body(mock_get):
    mock_get.return_value = _response(200, b"<html><p>hello</p></html>", "text/html")

    result = RequestsToolSpec().get_request("https://example.com/page")

    assert result == "<html><p>hello</p></html>"


@patch("requests.delete")
def test_delete_with_empty_body(mock_delete):
    mock_delete.return_value = _response(204, b"", "text/plain")

    result = RequestsToolSpec().delete_request("https://example.com/items/1")

    assert result == ""


@patch("requests.post")
def test_post_still_returns_json(mock_post):
    mock_post.return_value = _response(201, b'{"id": 1}', "application/json")

    result = RequestsToolSpec().post_request("https://example.com/items", body={})

    assert result == {"id": 1}

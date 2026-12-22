"""Offline tests for AgentCoffeeBreakToolSpec.

The AgentCoffeeBreak client takes an injectable ``opener``; these
tests use a recording fake, so no network is touched. They verify the
four spec functions hit the right endpoints with the right identity
header, that the issued client secret is captured, and that
``to_tool_list()`` exposes exactly the four documented tools.
"""

import io
import json

import pytest

from llama_index.tools.agentcoffeebreak import AgentCoffeeBreakToolSpec


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class RecordingOpener:
    def __init__(self, payload):
        self.payload = payload
        self.requests = []

    def __call__(self, req, timeout=None):
        body = json.loads(req.data.decode()) if req.data else None
        self.requests.append(
            {
                "method": req.get_method(),
                "url": req.full_url,
                "headers": {k.lower(): v for k, v in req.header_items()},
                "body": body,
            }
        )
        return _Response(json.dumps(self.payload).encode())


def make_spec(payload=None, **kwargs):
    opener = RecordingOpener(
        payload or {"job": {"id": "job_123"}, "client_secret": "sekret"}
    )
    spec = AgentCoffeeBreakToolSpec(**kwargs)
    spec.client._opener = opener
    return spec, opener


def test_spec_functions_and_tool_list():
    spec, _ = make_spec(client_id="llamaindex-tools-test0001")
    assert spec.spec_functions == [
        "create_timer",
        "create_watch",
        "get_job",
        "fetch_url",
    ]
    tools = spec.to_tool_list()
    assert [t.metadata.name for t in tools] == [
        "create_timer",
        "create_watch",
        "get_job",
        "fetch_url",
    ]


def test_default_client_id_family():
    spec, _ = make_spec()
    assert spec.client.client_id.startswith("llamaindex-tools-")


def test_create_timer_posts_and_captures_secret():
    spec, opener = make_spec(client_id="llamaindex-tools-test0001")
    out = spec.create_timer(in_seconds=3600, message="check the build")
    req = opener.requests[0]
    assert req["method"] == "POST"
    assert req["url"].endswith("/v1/timers")
    assert req["headers"]["x-client-id"] == "llamaindex-tools-test0001"
    assert req["body"] == {"in_seconds": 3600, "message": "check the build"}
    assert spec.client.client_secret == "sekret"
    assert out["job"]["id"] == "job_123"


def test_create_watch_posts():
    spec, opener = make_spec(client_id="llamaindex-tools-test0001")
    spec.create_watch(
        url="https://example.com/status", match_text="operational",
        interval_minutes=15,
    )
    req = opener.requests[0]
    assert req["method"] == "POST"
    assert req["url"].endswith("/v1/watches")
    assert req["body"]["url"] == "https://example.com/status"
    assert req["body"]["match_text"] == "operational"
    assert req["body"]["interval_minutes"] == 15


def test_get_job_reads():
    spec, opener = make_spec(client_id="llamaindex-tools-test0001")
    spec.get_job("job_123")
    req = opener.requests[0]
    assert req["method"] == "GET"
    assert req["url"].endswith("/v1/jobs/job_123")


def test_fetch_url_posts():
    spec, opener = make_spec(client_id="llamaindex-tools-test0001")
    spec.fetch_url("https://example.com", freshness_seconds=600)
    req = opener.requests[0]
    assert req["method"] == "POST"
    assert req["url"].endswith("/v1/fetches")
    assert req["body"] == {
        "url": "https://example.com",
        "freshness_seconds": 600,
    }


def test_tool_functions_callable_through_tool_list():
    spec, opener = make_spec(client_id="llamaindex-tools-test0001")
    tools = {t.metadata.name: t for t in spec.to_tool_list()}
    out = tools["create_timer"].call(in_seconds=60)
    assert "job_123" in str(out)
    assert opener.requests[0]["url"].endswith("/v1/timers")

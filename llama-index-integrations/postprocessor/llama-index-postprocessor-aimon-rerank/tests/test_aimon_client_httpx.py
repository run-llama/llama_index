"""
Exercise the real `aimon` SDK (not the fake module used in
test_postprocessor_aimon_rerank.py) against an in-process httpx transport, so
the request path through aimon, httpx and anyio is covered without network.
"""

import asyncio
import importlib
import json
import sys

import httpx
import pytest
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode
from llama_index.postprocessor.aimon_rerank import AIMonRerank

BASE_URL = "http://aimon.test"


def _is_aimon(name: str) -> bool:
    return name == "aimon" or name.startswith("aimon.")


@pytest.fixture
def real_aimon():
    """Import the installed aimon package, then restore whatever was there before."""
    saved = {k: v for k, v in sys.modules.items() if _is_aimon(k)}
    for name in saved:
        del sys.modules[name]
    try:
        yield importlib.import_module("aimon")
    finally:
        for name in [k for k in sys.modules if _is_aimon(k)]:
            del sys.modules[name]
        sys.modules.update(saved)


def _rerank_handler(calls: list):
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        assert request.url.path == "/v1/rerank-icl"
        body = json.loads(request.content)
        # Score each document by its word count, as the real API returns 0-100 scores.
        return httpx.Response(
            200, json=[[len(doc.split()) for doc in body["context_docs"]]]
        )

    return handler


def test_rerank_through_real_aimon_client(real_aimon):
    calls: list = []
    reranker = AIMonRerank(api_key="testkey", top_n=2)
    assert isinstance(reranker._client, real_aimon.Client)

    reranker._client = real_aimon.Client(
        auth_header="Bearer testkey",
        base_url=BASE_URL,
        http_client=httpx.Client(transport=httpx.MockTransport(_rerank_handler(calls))),
    )
    nodes = [
        NodeWithScore(node=TextNode(text="word " * n), score=0) for n in (10, 30, 20)
    ]
    result = reranker.postprocess_nodes(nodes, QueryBundle(query_str="test query"))

    assert [n.score for n in result] == [0.3, 0.2]
    assert len(calls) == 1
    assert calls[0].headers["Authorization"] == "Bearer testkey"
    body = json.loads(calls[0].content)
    assert body["queries"] == ["test query"]
    assert body["task_definition"] == reranker.task_definition


def test_async_client_retry_uses_anyio(real_aimon, monkeypatch):
    """A retried request sleeps via anyio.sleep in aimon's async client."""
    import anyio

    calls: list = []
    sleeps: list = []
    real_sleep = anyio.sleep

    async def spy_sleep(seconds):
        sleeps.append(seconds)
        await real_sleep(seconds)

    monkeypatch.setattr(anyio, "sleep", spy_sleep)
    handler = _rerank_handler(calls)

    def flaky(request: httpx.Request) -> httpx.Response:
        if not calls:
            calls.append(request)
            return httpx.Response(503, headers={"retry-after-ms": "10"})
        return handler(request)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(flaky)) as http:
            client = real_aimon.AsyncClient(
                auth_header="Bearer testkey",
                base_url=BASE_URL,
                http_client=http,
                max_retries=1,
            )
            return await client.retrieval.rerank(
                context_docs=["a b", "a b c"],
                queries=["q"],
                task_definition="t",
            )

    assert asyncio.run(run()) == [[2.0, 3.0]]
    assert len(calls) == 2
    assert sleeps == [0.01]

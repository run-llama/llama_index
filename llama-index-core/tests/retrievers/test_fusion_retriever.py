import pytest

from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.base.llms.types import CompletionResponse
from llama_index.core.llms.mock import MockLLM
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode


class MockRetriever(BaseRetriever):
    def _retrieve(self, query_bundle: QueryBundle):
        return [NodeWithScore(node=TextNode(text="result"), score=1.0)]


@pytest.mark.asyncio
async def test_aretrieve_uses_async_query_generation():
    async_called = []

    class AsyncTrackingLLM(MockLLM):
        def complete(self, prompt: str, formatted: bool = False, **kwargs):
            raise AssertionError("sync complete() must not be called from _aretrieve")

        async def acomplete(self, prompt: str, formatted: bool = False, **kwargs):
            async_called.append(True)
            return CompletionResponse(text="q1\nq2\nq3")

    retriever = QueryFusionRetriever(
        retrievers=[MockRetriever()],
        llm=AsyncTrackingLLM(),
        num_queries=4,
    )

    await retriever.aretrieve("test query")

    assert async_called


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_query_fences_with_outer_whitespace(use_async):
    retriever = QueryFusionRetriever(
        retrievers=[MockRetriever()],
        llm=MockLLM(),
        query_gen_prompt="{query}",
        num_queries=3,
    )
    response = " \n```\nfirst\nsecond\n```\n"
    if use_async:
        queries = await retriever._aget_queries(response)
    else:
        queries = retriever._get_queries(response)

    assert [q.query_str for q in queries] == ["first", "second"]

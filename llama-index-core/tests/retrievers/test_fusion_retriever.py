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


def test_sync_retrieve_does_not_share_embeddings_between_retrievers():
    from llama_index.core import VectorStoreIndex
    from llama_index.core.embeddings import MockEmbedding

    retrievers = [
        VectorStoreIndex(
            [TextNode(text=f"document {dim}")],
            embed_model=MockEmbedding(embed_dim=dim),
        ).as_retriever()
        for dim in (2, 3)
    ]
    fusion = QueryFusionRetriever(
        retrievers, llm=MockLLM(), num_queries=1, use_async=False
    )

    nodes = fusion.retrieve("test")

    assert {n.node.get_content() for n in nodes} == {"document 2", "document 3"}

import pytest

from llama_index.core import VectorStoreIndex
from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.base.llms.types import CompletionResponse
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.llms.mock import MockLLM
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode


class MockRetriever(BaseRetriever):
    def _retrieve(self, query_bundle: QueryBundle):
        return [NodeWithScore(node=TextNode(text="result"), score=1.0)]


def test_sync_retrieval_uses_each_retrievers_embedding() -> None:
    splitter = SentenceSplitter(tokenizer=str.split, chunking_tokenizer_fn=str.split)
    retrievers = [
        VectorStoreIndex(
            [TextNode(text=f"document {dimension}")],
            embed_model=MockEmbedding(embed_dim=dimension),
            transformations=[splitter],
        ).as_retriever()
        for dimension in (2, 3)
    ]
    fusion = QueryFusionRetriever(
        retrievers, llm=MockLLM(), num_queries=1, use_async=False
    )
    query = QueryBundle("test query")

    results = fusion.retrieve(query)

    assert {result.text for result in results} == {"document 2", "document 3"}
    assert query.embedding is None


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["retrieve", "aretrieve"])
async def test_async_retrieval_isolates_query_bundles(method: str) -> None:
    class MutatingRetriever(BaseRetriever):
        def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
            assert query_bundle.embedding is None
            query_bundle.embedding = [1.0]
            return []

    fusion = QueryFusionRetriever(
        [MutatingRetriever(), MutatingRetriever()],
        llm=MockLLM(),
        num_queries=1,
        use_async=True,
    )
    query = QueryBundle("test query")

    if method == "retrieve":
        fusion.retrieve(query)
    else:
        await fusion.aretrieve(query)

    assert query.embedding is None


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

from unittest.mock import Mock

import pytest

from llama_index.core import VectorStoreIndex
from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.base.base_selector import (
    BaseSelector,
    SelectorResult,
    SingleSelection,
)
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.llms.mock import MockLLM
from llama_index.core.retrievers import RouterRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode
from llama_index.core.tools.retriever_tool import RetrieverTool


def _selector_for_all(count):
    """A selector that picks every candidate, in order."""
    selector = Mock(spec=BaseSelector)
    selections = SelectorResult(
        selections=[SingleSelection(index=i, reason="relevant") for i in range(count)]
    )
    selector.select.return_value = selections
    selector.aselect.return_value = selections
    return selector


def _router_over_indexes(embed_dims):
    """A router over one index per embedding dimension, with every index selected."""
    tools = [
        RetrieverTool.from_defaults(
            VectorStoreIndex(
                [TextNode(text=f"doc-{dim}")], embed_model=MockEmbedding(embed_dim=dim)
            ).as_retriever()
        )
        for dim in embed_dims
    ]
    return RouterRetriever(_selector_for_all(len(embed_dims)), tools, llm=MockLLM())


class RecordingRetriever(BaseRetriever):
    """Records the query bundle it is handed, so two retrievers can be compared."""

    def __init__(self, seen: list) -> None:
        self._seen = seen
        super().__init__()

    def _retrieve(self, query_bundle: QueryBundle):
        self._seen.append(query_bundle)
        return [NodeWithScore(node=TextNode(text="hit"), score=1.0)]

    async def _aretrieve(self, query_bundle: QueryBundle):
        return self._retrieve(query_bundle)


def _recording_router(count=2):
    seen = []
    tools = [
        RetrieverTool.from_defaults(RecordingRetriever(seen), name=f"tool-{i}")
        for i in range(count)
    ]
    return RouterRetriever(_selector_for_all(count), tools, llm=MockLLM()), seen


def test_retrieve_embeds_the_query_once_per_selected_retriever():
    """Each retriever must embed the query with its own model, even when dimensions differ."""
    router = _router_over_indexes([2, 3])
    query = QueryBundle("search both indexes")

    nodes = router.retrieve(query)

    assert sorted(n.get_content() for n in nodes) == ["doc-2", "doc-3"]
    assert query.embedding is None


@pytest.mark.asyncio
async def test_aretrieve_embeds_the_query_once_per_selected_retriever():
    """The async path must not share one bundle either."""
    router = _router_over_indexes([2, 3])
    query = QueryBundle("search both indexes")

    nodes = await router.aretrieve(query)

    assert sorted(n.get_content() for n in nodes) == ["doc-2", "doc-3"]
    assert query.embedding is None


def test_retrieve_gives_each_selected_retriever_its_own_query_bundle():
    """A shared bundle would carry the first retriever's embedding into the next."""
    router, seen = _recording_router()
    query = QueryBundle("search both indexes")

    router.retrieve(query)

    assert len(seen) == 2
    assert seen[0] is not seen[1]
    assert all(bundle is not query for bundle in seen)


@pytest.mark.asyncio
async def test_aretrieve_gives_each_selected_retriever_its_own_query_bundle():
    router, seen = _recording_router()
    query = QueryBundle("search both indexes")

    await router.aretrieve(query)

    assert len(seen) == 2
    assert seen[0] is not seen[1]
    assert all(bundle is not query for bundle in seen)

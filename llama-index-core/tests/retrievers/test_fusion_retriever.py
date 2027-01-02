from unittest.mock import Mock

import pytest

from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.base.llms.types import CompletionResponse
from llama_index.core.llms.mock import MockLLM
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.retrievers.fusion_retriever import FUSION_MODES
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


@pytest.mark.parametrize(
    "mode",
    [
        FUSION_MODES.RECIPROCAL_RANK,
        FUSION_MODES.RELATIVE_SCORE,
        FUSION_MODES.DIST_BASED_SCORE,
    ],
)
def test_fusion_counts_only_best_match_per_result_list(mode):
    def retrieve(duplicate):
        nodes = [
            NodeWithScore(node=TextNode(id_="a", text="Answer"), score=0.95),
            NodeWithScore(node=TextNode(id_="b", text="Footer"), score=0.90),
            NodeWithScore(node=TextNode(id_="c", text="Other"), score=0.10),
        ]
        if duplicate:
            # The first occurrence need not have the highest score.
            nodes.insert(
                0, NodeWithScore(node=TextNode(id_="b2", text="Footer"), score=0.85)
            )
        source = Mock(spec=BaseRetriever)
        source.retrieve.return_value = nodes
        return QueryFusionRetriever(
            retrievers=[source],
            llm=MockLLM(),
            num_queries=1,
            similarity_top_k=3,
            use_async=False,
            mode=mode,
        ).retrieve("query")

    expected = retrieve(duplicate=False)
    actual = retrieve(duplicate=True)
    assert [n.node_id for n in actual] == ["a", "b", "c"]
    assert [n.score for n in actual] == pytest.approx([n.score for n in expected])


@pytest.mark.parametrize(
    ("mode", "expected_score"),
    [
        (FUSION_MODES.RECIPROCAL_RANK, 2 / 60),
        (FUSION_MODES.RELATIVE_SCORE, 1.0),
        (FUSION_MODES.DIST_BASED_SCORE, 1.0),
    ],
)
def test_fusion_combines_matches_across_retrievers(mode, expected_score):
    retriever = QueryFusionRetriever(
        retrievers=[MockRetriever(), MockRetriever()],
        llm=MockLLM(),
        num_queries=1,
        use_async=False,
        mode=mode,
    )
    result = retriever.retrieve("query")
    assert len(result) == 1
    assert result[0].score == pytest.approx(expected_score)

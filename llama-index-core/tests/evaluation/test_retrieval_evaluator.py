from typing import List

import pytest
from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.evaluation import RetrieverEvaluator
from llama_index.core.schema import (
    MediaResource,
    Node,
    NodeWithScore,
    QueryBundle,
    TextNode,
)


class _StaticRetriever(BaseRetriever):
    """Retriever that always returns the same nodes."""

    def __init__(self, nodes: List[NodeWithScore]) -> None:
        super().__init__()
        self._nodes = nodes

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        return self._nodes


@pytest.mark.asyncio
async def test_evaluator_accepts_text_bearing_modern_node() -> None:
    """A `Node` carrying a text resource must be evaluatable like a `TextNode`."""
    node = NodeWithScore(
        node=Node(id_="n1", text_resource=MediaResource(text="evidence")),
        score=1.0,
    )
    evaluator = RetrieverEvaluator.from_metric_names(
        ["hit_rate"], retriever=_StaticRetriever([node])
    )

    result = await evaluator.aevaluate(query="test", expected_ids=["n1"])

    assert result.retrieved_ids == ["n1"]
    assert result.retrieved_texts == ["evidence"]
    assert result.metric_vals_dict["hit_rate"] == 1.0


@pytest.mark.asyncio
async def test_evaluator_keeps_text_node_content() -> None:
    """Legacy `TextNode` results keep reporting their text unchanged."""
    node = NodeWithScore(node=TextNode(id_="n1", text="legacy"), score=1.0)
    evaluator = RetrieverEvaluator.from_metric_names(
        ["mrr"], retriever=_StaticRetriever([node])
    )

    result = await evaluator.aevaluate(query="test", expected_ids=["n1"])

    assert result.retrieved_texts == ["legacy"]
    assert result.metric_vals_dict["mrr"] == 1.0

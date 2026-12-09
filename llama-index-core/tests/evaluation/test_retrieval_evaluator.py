"""
Regression tests for MultiModalRetrieverEvaluator with modern Nodes.

A modern `Node` (unified multimodal type) is a sibling of `TextNode`, not a
subclass, so the evaluator's isinstance partition used to drop it silently
from both the text and image lists: retrieved ids came back empty and
`aevaluate` raised `ValueError: Retrieved ids and expected ids must be
provided`. These tests pin the fix: modern nodes are classified by the
content they carry, and text is read via `get_content()`.
"""

import pytest

from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.evaluation.retrieval.base import RetrievalEvalMode
from llama_index.core.evaluation.retrieval.evaluator import (
    MultiModalRetrieverEvaluator,
)
from llama_index.core.schema import (
    MediaResource,
    Node,
    NodeWithScore,
    QueryBundle,
    TextNode,
)


class _ModernTextRetriever(BaseRetriever):
    def _retrieve(self, query_bundle: QueryBundle):
        return [
            NodeWithScore(
                node=Node(id_="n1", text_resource=MediaResource(text="evidence")),
                score=1.0,
            )
        ]


class _LegacyTextRetriever(BaseRetriever):
    def _retrieve(self, query_bundle: QueryBundle):
        return [NodeWithScore(node=TextNode(id_="n1", text="evidence"), score=1.0)]


class _ModernImageRetriever(BaseRetriever):
    def _retrieve(self, query_bundle: QueryBundle):
        return [
            NodeWithScore(
                node=Node(
                    id_="n1",
                    image_resource=MediaResource(url="https://example.com/n1.png"),
                ),
                score=1.0,
            )
        ]


def _evaluator(retriever):
    return MultiModalRetrieverEvaluator.from_metric_names(
        ["hit_rate"], retriever=retriever
    )


@pytest.mark.asyncio
async def test_multimodal_evaluator_keeps_modern_text_node():
    result = await _evaluator(_ModernTextRetriever()).aevaluate(
        query="test", expected_ids=["n1"]
    )
    assert result.retrieved_ids == ["n1"]
    assert result.retrieved_texts == ["evidence"]
    assert result.metric_vals_dict["hit_rate"] == 1.0


@pytest.mark.asyncio
async def test_multimodal_evaluator_keeps_legacy_text_node():
    result = await _evaluator(_LegacyTextRetriever()).aevaluate(
        query="test", expected_ids=["n1"]
    )
    assert result.retrieved_ids == ["n1"]
    assert result.retrieved_texts == ["evidence"]
    assert result.metric_vals_dict["hit_rate"] == 1.0


@pytest.mark.asyncio
async def test_multimodal_evaluator_keeps_modern_image_node():
    result = await _evaluator(_ModernImageRetriever()).aevaluate(
        query="test", expected_ids=["n1"], mode=RetrievalEvalMode.IMAGE
    )
    assert result.retrieved_ids == ["n1"]
    assert result.metric_vals_dict["hit_rate"] == 1.0

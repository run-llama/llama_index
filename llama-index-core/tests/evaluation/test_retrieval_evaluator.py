from typing import List, Optional, Type

import pytest

from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.evaluation import (
    MultiModalRetrieverEvaluator,
    RetrieverEvaluator,
)
from llama_index.core.evaluation.retrieval.base import BaseRetrievalEvaluator
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode


class MockRetriever(BaseRetriever):
    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        return [
            NodeWithScore(node=TextNode(id_="a", text="first")),
            NodeWithScore(node=TextNode(id_="b", text="second")),
        ]


class AsyncOnlyPostprocessor(BaseNodePostprocessor):
    """Keeps the first node, and fails if the sync version is used."""

    def _postprocess_nodes(
        self,
        nodes: List[NodeWithScore],
        query_bundle: Optional[QueryBundle] = None,
    ) -> List[NodeWithScore]:
        raise AssertionError("sync postprocessing was used in an async path")

    async def _apostprocess_nodes(
        self,
        nodes: List[NodeWithScore],
        query_bundle: Optional[QueryBundle] = None,
    ) -> List[NodeWithScore]:
        return nodes[:1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "evaluator_cls", [RetrieverEvaluator, MultiModalRetrieverEvaluator]
)
async def test_aevaluate_uses_async_postprocessing(
    evaluator_cls: Type[BaseRetrievalEvaluator],
) -> None:
    evaluator = evaluator_cls.from_metric_names(
        ["hit_rate"],
        retriever=MockRetriever(),
        node_postprocessors=[AsyncOnlyPostprocessor()],
    )

    result = await evaluator.aevaluate(query="test", expected_ids=["a"])

    assert result.retrieved_ids == ["a"]
from typing import List, Optional

import pytest

from llama_index.core.indices.list.base import SummaryIndex
from llama_index.core.objects.base import ObjectIndex
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import NodeWithScore, QueryBundle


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
async def test_aretrieve_uses_async_postprocessing() -> None:
    obj_index = ObjectIndex.from_objects(["a", "b"], index_cls=SummaryIndex)
    retriever = obj_index.as_retriever(node_postprocessors=[AsyncOnlyPostprocessor()])

    assert await retriever.aretrieve("test") == ["a"]
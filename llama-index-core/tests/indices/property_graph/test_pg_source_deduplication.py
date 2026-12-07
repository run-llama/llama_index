from unittest.mock import AsyncMock, MagicMock

import pytest

from llama_index.core.indices.property_graph.retriever import PGRetriever
from llama_index.core.indices.property_graph.sub_retrievers.base import BasePGRetriever
from llama_index.core.schema import (
    NodeRelationship,
    NodeWithScore,
    QueryBundle,
    RelatedNodeInfo,
    TextNode,
)


def make_node(node_id: str, source_id: str | None = None) -> NodeWithScore:
    relationships = (
        {NodeRelationship.SOURCE: RelatedNodeInfo(node_id=source_id)}
        if source_id is not None
        else {}
    )
    return NodeWithScore(
        node=TextNode(id_=node_id, text="same fact", relationships=relationships),
        score=1.0,
    )


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("by_source", [False, True])
def test_pg_retriever_source_aware_deduplication(
    use_async: bool, by_source: bool
) -> None:
    nodes = [
        make_node("1", "a"),
        make_node("2", "b"),
        make_node("3", "a"),
        make_node("4"),
        make_node("5"),
        make_node("4"),
    ]
    first = MagicMock(spec=BasePGRetriever)
    first.retrieve.return_value = nodes[:2]
    first.aretrieve = AsyncMock(return_value=nodes[:2])
    second = MagicMock(spec=BasePGRetriever)
    second.retrieve.return_value = nodes[2:]
    second.aretrieve = AsyncMock(return_value=nodes[2:])
    retriever = PGRetriever(
        [first, second], use_async=use_async, deduplicate_by_source=by_source
    )
    result = retriever._retrieve(QueryBundle("question"))
    assert [node.node_id for node in result] == (
        ["1", "2", "4", "5"] if by_source else ["1"]
    )

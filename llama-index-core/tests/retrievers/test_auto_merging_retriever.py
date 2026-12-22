"""Tests for AutoMergingRetriever."""

from typing import List

from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.retrievers.auto_merging_retriever import AutoMergingRetriever
from llama_index.core.schema import (
    NodeRelationship,
    NodeWithScore,
    QueryBundle,
    RelatedNodeInfo,
    TextNode,
)
from llama_index.core.storage.storage_context import StorageContext


class _StubRetriever(BaseRetriever):
    def __init__(self, nodes: List[NodeWithScore]) -> None:
        self._nodes = nodes
        super().__init__()

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        return list(self._nodes)


def test_try_merging_terminates_without_duplicate_parents_on_gap_merge() -> None:
    """Gap node merging into a separate parent must not duplicate the parent or loop."""
    parent = TextNode(id_="P", text="parent of B")
    node_a = TextNode(id_="A", text="a")
    node_b = TextNode(id_="B", text="b")
    node_c = TextNode(id_="C", text="c")

    node_a.relationships[NodeRelationship.NEXT] = RelatedNodeInfo(node_id="B")
    node_b.relationships[NodeRelationship.PREVIOUS] = RelatedNodeInfo(node_id="A")
    node_b.relationships[NodeRelationship.NEXT] = RelatedNodeInfo(node_id="C")
    node_b.relationships[NodeRelationship.PARENT] = RelatedNodeInfo(node_id="P")
    node_c.relationships[NodeRelationship.PREVIOUS] = RelatedNodeInfo(node_id="B")
    parent.relationships[NodeRelationship.CHILD] = [RelatedNodeInfo(node_id="B")]

    sc = StorageContext.from_defaults()
    sc.docstore.add_documents([parent, node_a, node_b, node_c])
    initial = [
        NodeWithScore(node=node_a, score=0.9),
        NodeWithScore(node=node_c, score=0.8),
    ]
    retriever = AutoMergingRetriever(
        vector_retriever=_StubRetriever(initial),
        storage_context=sc,
        simple_ratio_thresh=0.5,
    )

    cur = initial
    iterations = 0
    is_changed = True
    while is_changed and iterations < 10:
        cur, is_changed = retriever._try_merging(cur)
        iterations += 1

    assert not is_changed, f"Did not terminate after {iterations} iterations"
    ids = [n.node.node_id for n in cur]
    assert ids.count("P") == 1, f"Duplicate parent nodes returned: {ids}"
    assert set(ids) == {"A", "C", "P"}


def test_fill_in_and_merge_same_parent_still_merges_all_children() -> None:
    """Normal gap-fill + merge where A, B, C share parent P still collapses to P."""
    parent = TextNode(id_="P", text="parent of A, B, C")
    node_a = TextNode(id_="A", text="a")
    node_b = TextNode(id_="B", text="b")
    node_c = TextNode(id_="C", text="c")

    node_a.relationships[NodeRelationship.NEXT] = RelatedNodeInfo(node_id="B")
    node_b.relationships[NodeRelationship.PREVIOUS] = RelatedNodeInfo(node_id="A")
    node_b.relationships[NodeRelationship.NEXT] = RelatedNodeInfo(node_id="C")
    node_c.relationships[NodeRelationship.PREVIOUS] = RelatedNodeInfo(node_id="B")
    for child in (node_a, node_b, node_c):
        child.relationships[NodeRelationship.PARENT] = RelatedNodeInfo(node_id="P")
    parent.relationships[NodeRelationship.CHILD] = [
        RelatedNodeInfo(node_id="A"),
        RelatedNodeInfo(node_id="B"),
        RelatedNodeInfo(node_id="C"),
    ]

    sc = StorageContext.from_defaults()
    sc.docstore.add_documents([parent, node_a, node_b, node_c])
    initial = [
        NodeWithScore(node=node_a, score=0.9),
        NodeWithScore(node=node_c, score=0.7),
    ]
    retriever = AutoMergingRetriever(
        vector_retriever=_StubRetriever(initial),
        storage_context=sc,
        simple_ratio_thresh=0.5,
    )

    result = retriever.retrieve("query")
    assert [n.node.node_id for n in result] == ["P"]

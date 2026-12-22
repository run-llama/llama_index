"""
Tests that AutoMergingRetriever respects the child retriever's metadata filters.

Reproduces https://github.com/run-llama/llama_index/issues/24630: nodes fetched
from the docstore after the vector store query (merged parents, gap nodes)
bypassed the retriever's MetadataFilters, leaking filtered-out content.
"""

from typing import List, Optional

from llama_index.core.indices.query.schema import QueryBundle
from llama_index.core.retrievers.auto_merging_retriever import AutoMergingRetriever
from llama_index.core.schema import (
    NodeRelationship,
    NodeWithScore,
    TextNode,
)
from llama_index.core.vector_stores.types import MetadataFilters
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.core.storage.storage_context import StorageContext
from llama_index.core.vector_stores.types import FilterOperator, MetadataFilter


def _build_tree(
    storage_context: StorageContext,
) -> tuple:
    """Build a parent with four children, one belonging to tenant B."""
    parent = TextNode(text="parent", id_="p")
    children = []
    for i in range(1, 5):
        child = TextNode(
            text=f"section {i}",
            id_=f"c{i}",
            metadata={"tenant": "B" if i == 4 else "A"},
        )
        child.relationships[NodeRelationship.PARENT] = (
            parent.as_related_node_info()
        )
        children.append(child)

    # children need relationships to each other so the parent can enumerate them
    parent.relationships[NodeRelationship.CHILD] = [
        c.as_related_node_info() for c in children
    ]
    storage_context.docstore.add_documents([parent, *children])
    return parent, children


class MockVectorRetriever:
    """Minimal stand-in exposing the `_filters` attribute of VectorIndexRetriever."""

    def __init__(self, nodes: List[NodeWithScore], filters: Optional[MetadataFilters]):
        self._nodes = nodes
        self._filters = filters

    def retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        return self._nodes


def _tenant_filters() -> MetadataFilters:
    return MetadataFilters(
        filters=[
            MetadataFilter(key="tenant", value="A", operator=FilterOperator.EQ)
        ]
    )


def test_merging_skipped_when_a_child_fails_filter():
    storage_context = StorageContext.from_defaults(
        docstore=SimpleDocumentStore()
    )
    parent, children = _build_tree(storage_context)
    # retrieved children: only tenant-A sections 1-3 -> ratio 3/4 > 0.5
    retrieved = [NodeWithScore(node=c, score=1.0) for c in children[:3]]

    retriever = AutoMergingRetriever(
        vector_retriever=MockVectorRetriever(retrieved, _tenant_filters()),
        storage_context=storage_context,
        simple_ratio_thresh=0.5,
    )

    merged, _ = retriever._get_parents_and_merge(retrieved)

    # parent contains section 4 (tenant B): must NOT be merged in
    assert all(n.node.node_id != "p" for n in merged)
    assert {n.node.node_id for n in merged} == {"c1", "c2", "c3"}


def test_merging_happens_when_all_children_pass_filter():
    storage_context = StorageContext.from_defaults(
        docstore=SimpleDocumentStore()
    )
    parent, children = _build_tree(storage_context)
    # tenant-B section is excluded from the docstore-facing filters by
    # giving child 4 a passing tenant: build a tree where all children are A
    c4 = storage_context.docstore.get_document("c4")
    c4.metadata["tenant"] = "A"
    storage_context.docstore.add_documents([c4])

    retrieved = [NodeWithScore(node=c, score=1.0) for c in children[:3]]
    retriever = AutoMergingRetriever(
        vector_retriever=MockVectorRetriever(retrieved, _tenant_filters()),
        storage_context=storage_context,
        simple_ratio_thresh=0.5,
    )

    merged, _ = retriever._get_parents_and_merge(retrieved)

    assert any(n.node.node_id == "p" for n in merged)
    assert not any(n.node.node_id in {"c1", "c2", "c3"} for n in merged)


def test_no_regression_when_child_retriever_has_no_filters():
    storage_context = StorageContext.from_defaults(
        docstore=SimpleDocumentStore()
    )
    parent, children = _build_tree(storage_context)
    retrieved = [NodeWithScore(node=c, score=1.0) for c in children[:3]]

    retriever = AutoMergingRetriever(
        vector_retriever=MockVectorRetriever(retrieved, None),
        storage_context=storage_context,
        simple_ratio_thresh=0.5,
    )

    merged, _ = retriever._get_parents_and_merge(retrieved)

    # without filters the tenant-B child must not block the merge
    assert any(n.node.node_id == "p" for n in merged)


def test_gap_node_failing_filter_is_not_filled_in():
    storage_context = StorageContext.from_defaults(
        docstore=SimpleDocumentStore()
    )
    gap = TextNode(
        text="gap secret", id_="gap", metadata={"tenant": "B"}
    )
    first = TextNode(text="first", id_="n1", metadata={"tenant": "A"})
    second = TextNode(text="second", id_="n2", metadata={"tenant": "A"})
    first.relationships[NodeRelationship.NEXT] = gap.as_related_node_info()
    second.relationships[NodeRelationship.PREVIOUS] = gap.as_related_node_info()
    storage_context.docstore.add_documents([gap, first, second])

    retrieved = [
        NodeWithScore(node=first, score=1.0),
        NodeWithScore(node=second, score=1.0),
    ]
    retriever = AutoMergingRetriever(
        vector_retriever=MockVectorRetriever(retrieved, _tenant_filters()),
        storage_context=storage_context,
        simple_ratio_thresh=0.5,
    )

    filled, _ = retriever._fill_in_nodes(retrieved)

    assert [n.node.node_id for n in filled] == ["n1", "n2"]

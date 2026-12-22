"""Test document summary index."""

from typing import List

import pytest
from llama_index.core.indices.document_summary.base import DocumentSummaryIndex
from llama_index.core.schema import Document


def test_build_index(
    docs: List[Document],
    index: DocumentSummaryIndex,
) -> None:
    """Test build tree."""
    test = index.get_document_summary("doc_1")
    assert test == "summary_query:This is a test v2."
    test4 = index.get_document_summary("doc_4")
    assert test4 == "summary_query:Hello world."

    all_ref_doc_info = index.ref_doc_info
    for idx, (doc_id, ref_doc_info) in enumerate(all_ref_doc_info.items()):
        assert docs[idx].doc_id == doc_id
        assert len(ref_doc_info.node_ids) == 2


def test_delete_ref_doc(
    docs: List[Document],
    index: DocumentSummaryIndex,
) -> None:
    """Test delete node."""
    index.delete_ref_doc("doc_1")

    # assert that error is raised for doc_1
    with pytest.raises(ValueError):
        index.get_document_summary("doc_1")

    assert index.get_document_summary("doc_2") == "summary_query:This is another test."
    assert index.get_document_summary("doc_3") == "summary_query:This is a test."
    assert index.get_document_summary("doc_4") == "summary_query:Hello world."

    assert len(index.ref_doc_info) == 3
    assert len(index.index_struct.doc_id_to_summary_id) == 3
    assert len(index.index_struct.node_id_to_summary_id) == 3
    assert len(index.index_struct.summary_id_to_node_ids) == 3

    assert len(index.vector_store._data.embedding_dict) == 3  # type: ignore


def test_delete_nodes(
    docs: List[Document],
    index: DocumentSummaryIndex,
) -> None:
    """Test delete node."""
    nodes = list(index.index_struct.node_id_to_summary_id.keys())
    index.delete_nodes([nodes[0], nodes[1]])

    assert len(index.ref_doc_info) == 2
    assert len(index.index_struct.doc_id_to_summary_id) == 2
    assert len(index.index_struct.node_id_to_summary_id) == 2
    assert len(index.index_struct.summary_id_to_node_ids) == 2

    assert len(index.vector_store._data.embedding_dict) == 2  # type: ignore


def test_delete_nodes_ignores_invalid_node_ids(
    index: DocumentSummaryIndex,
) -> None:
    before_node_to_summary = dict(index.index_struct.node_id_to_summary_id)
    before_summary_to_nodes = {
        summary_id: list(node_ids)
        for summary_id, node_ids in index.index_struct.summary_id_to_node_ids.items()
    }

    index.delete_nodes(["does_not_exist_1", "does_not_exist_2"])

    assert dict(index.index_struct.node_id_to_summary_id) == before_node_to_summary
    assert {
        summary_id: list(node_ids)
        for summary_id, node_ids in index.index_struct.summary_id_to_node_ids.items()
    } == before_summary_to_nodes


def test_delete_nodes_deletes_valid_ids_and_skips_invalid_ones(
    index: DocumentSummaryIndex,
) -> None:
    nodes = list(index.index_struct.node_id_to_summary_id.keys())
    valid_node_id = nodes[0]

    index.delete_nodes(["does_not_exist_1", valid_node_id, "does_not_exist_2"])

    assert valid_node_id not in index.index_struct.node_id_to_summary_id


def test_delete_nodes_persists_index_struct_on_partial_delete() -> None:
    """Partial deletion of a document's nodes must persist the updated index_struct."""
    from llama_index.core.data_structs.document_summary import IndexDocumentSummary
    from llama_index.core.schema import NodeRelationship, RelatedNodeInfo, TextNode
    from llama_index.core.storage.storage_context import StorageContext

    sc = StorageContext.from_defaults()
    index_struct = IndexDocumentSummary()
    summary = TextNode(
        id_="sum1",
        text="summary",
        relationships={NodeRelationship.SOURCE: RelatedNodeInfo(node_id="doc1")},
    )
    n1 = TextNode(
        id_="n1",
        text="chunk1",
        relationships={NodeRelationship.SOURCE: RelatedNodeInfo(node_id="doc1")},
    )
    n2 = TextNode(
        id_="n2",
        text="chunk2",
        relationships={NodeRelationship.SOURCE: RelatedNodeInfo(node_id="doc1")},
    )
    sc.docstore.add_documents([summary, n1, n2])
    index_struct.add_summary_and_nodes(summary, [n1, n2])
    sc.index_store.add_index_struct(index_struct)

    index = DocumentSummaryIndex.__new__(DocumentSummaryIndex)
    index._index_struct = index_struct
    index._storage_context = sc

    index.delete_nodes(["n1"])

    persisted = sc.index_store.get_index_struct(index_struct.index_id)
    assert persisted is not None
    assert "n1" not in persisted.node_id_to_summary_id
    assert persisted.summary_id_to_node_ids["sum1"] == ["n2"]

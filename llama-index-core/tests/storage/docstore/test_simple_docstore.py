"""Test docstore."""

from pathlib import Path
from typing import Optional

import pytest
from llama_index.core.schema import Document, NodeRelationship, RelatedNodeInfo, TextNode
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.core.storage.kvstore.simple_kvstore import SimpleKVStore


@pytest.fixture()
def simple_docstore(simple_kvstore: SimpleKVStore) -> SimpleDocumentStore:
    return SimpleDocumentStore(simple_kvstore=simple_kvstore)


def test_docstore(simple_docstore: SimpleDocumentStore) -> None:
    """Test docstore."""
    doc = Document(text="hello world", id_="d1", metadata={"foo": "bar"})
    node = TextNode(text="my node", id_="d2", metadata={"node": "info"})

    # test get document
    docstore = simple_docstore
    docstore.add_documents([doc, node])
    gd1 = docstore.get_document("d1")
    assert gd1 == doc
    gd2 = docstore.get_document("d2")
    assert gd2 == node


def test_docstore_persist(tmp_path: Path) -> None:
    """Test docstore."""
    persist_path = str(tmp_path / "test_file.txt")
    doc = Document(text="hello world", id_="d1", metadata={"foo": "bar"})
    node = TextNode(text="my node", id_="d2", metadata={"node": "info"})

    # add documents and then persist to dir
    docstore = SimpleDocumentStore()
    docstore.add_documents([doc, node])
    docstore.persist(persist_path)

    # load from persist dir and get documents
    new_docstore = SimpleDocumentStore.from_persist_path(persist_path)
    gd1 = new_docstore.get_document("d1")
    assert gd1 == doc
    gd2 = new_docstore.get_document("d2")
    assert gd2 == node


def test_docstore_dict() -> None:
    doc = Document(text="hello world", id_="d1", metadata={"foo": "bar"})
    node = TextNode(text="my node", id_="d2", metadata={"node": "info"})

    # add documents and then save to dict
    docstore = SimpleDocumentStore()
    docstore.add_documents([doc, node])
    save_dict = docstore.to_dict()

    # load from dict and get documents
    new_docstore = SimpleDocumentStore.from_dict(save_dict)
    gd1 = new_docstore.get_document("d1")
    assert gd1 == doc
    gd2 = new_docstore.get_document("d2")
    assert gd2 == node


def test_docstore_delete_document() -> None:
    doc = Document(text="hello world", id_="d1", metadata={"foo": "bar"})
    node = TextNode(text="my node", id_="d2", metadata={"node": "info"})

    docstore = SimpleDocumentStore()
    docstore.add_documents([doc, node])
    docstore.delete_document("d1")

    assert docstore._kvstore.get("d1", docstore._node_collection) is None
    assert docstore._kvstore.get("d1", docstore._metadata_collection) is None
    assert docstore._kvstore.get("d1", docstore._ref_doc_collection) is None

    assert docstore._kvstore.get("d2", docstore._node_collection) is not None
    assert docstore._kvstore.get("d2", docstore._metadata_collection) is not None


def test_docstore_delete_ref_doc() -> None:
    ref_doc = Document(text="hello world", id_="d1", metadata={"foo": "bar"})
    doc = Document(text="hello world", id_="d2", metadata={"foo": "bar"})
    doc.relationships[NodeRelationship.SOURCE] = ref_doc.as_related_node_info()
    node = TextNode(text="my node", id_="d3", metadata={"node": "info"})
    node.relationships[NodeRelationship.SOURCE] = ref_doc.as_related_node_info()

    docstore = SimpleDocumentStore()
    docstore.add_documents([ref_doc, doc, node])
    docstore.delete_ref_doc("d1")

    assert docstore._kvstore.get("d1", docstore._node_collection) is None
    assert docstore._kvstore.get("d1", docstore._metadata_collection) is None
    assert docstore._kvstore.get("d1", docstore._ref_doc_collection) is None
    assert docstore._kvstore.get("d2", docstore._node_collection) is None
    assert docstore._kvstore.get("d2", docstore._metadata_collection) is None
    assert docstore._kvstore.get("d2", docstore._ref_doc_collection) is None
    assert docstore._kvstore.get("d3", docstore._node_collection) is None
    assert docstore._kvstore.get("d3", docstore._metadata_collection) is None
    assert docstore._kvstore.get("d3", docstore._ref_doc_collection) is None


def test_docstore_delete_ref_doc_not_in_docstore() -> None:
    ref_doc = Document(text="hello world", id_="d1", metadata={"foo": "bar"})
    doc = Document(text="hello world", id_="d2", metadata={"foo": "bar"})
    doc.relationships[NodeRelationship.SOURCE] = ref_doc.as_related_node_info()
    node = TextNode(text="my node", id_="d3", metadata={"node": "info"})
    node.relationships[NodeRelationship.SOURCE] = ref_doc.as_related_node_info()

    docstore = SimpleDocumentStore()
    docstore.add_documents([doc, node])
    assert docstore._kvstore.get("d1", docstore._ref_doc_collection) is not None

    docstore.delete_ref_doc("d1")

    assert docstore._kvstore.get("d1", docstore._node_collection) is None
    assert docstore._kvstore.get("d1", docstore._metadata_collection) is None
    assert docstore._kvstore.get("d1", docstore._ref_doc_collection) is None
    assert docstore._kvstore.get("d2", docstore._node_collection) is None
    assert docstore._kvstore.get("d2", docstore._metadata_collection) is None
    assert docstore._kvstore.get("d2", docstore._ref_doc_collection) is None
    assert docstore._kvstore.get("d3", docstore._node_collection) is None
    assert docstore._kvstore.get("d3", docstore._metadata_collection) is None
    assert docstore._kvstore.get("d3", docstore._ref_doc_collection) is None


def test_docstore_delete_all_ref_doc_nodes() -> None:
    ref_doc = Document(text="hello world", id_="d1", metadata={"foo": "bar"})
    doc = Document(text="hello world", id_="d2", metadata={"foo": "bar"})
    doc.relationships[NodeRelationship.SOURCE] = ref_doc.as_related_node_info()
    node = TextNode(text="my node", id_="d3", metadata={"node": "info"})
    node.relationships[NodeRelationship.SOURCE] = ref_doc.as_related_node_info()

    docstore = SimpleDocumentStore()
    docstore.add_documents([ref_doc, doc, node])

    assert docstore._kvstore.get("d1", docstore._ref_doc_collection)["node_ids"] == [
        "d2",
        "d3",
    ]

    docstore.delete_document("d2")
    assert docstore._kvstore.get("d1", docstore._node_collection) is not None
    assert docstore._kvstore.get("d1", docstore._metadata_collection) is not None
    assert docstore._kvstore.get("d1", docstore._ref_doc_collection) is not None
    assert docstore._kvstore.get("d1", docstore._ref_doc_collection)["node_ids"] == [
        "d3"
    ]

    docstore.delete_document("d3")
    assert docstore._kvstore.get("d1", docstore._node_collection) is None
    assert docstore._kvstore.get("d1", docstore._metadata_collection) is None
    assert docstore._kvstore.get("d1", docstore._ref_doc_collection) is None


def test_docstore_update_node_source_removes_stale_ref_doc_link(tmp_path: Path) -> None:
    def make_chunk(source: str, text: str, node_id: str = "part") -> TextNode:
        return TextNode(
            id_=node_id,
            text=text,
            relationships={NodeRelationship.SOURCE: RelatedNodeInfo(node_id=source)},
        )

    store = SimpleDocumentStore()
    store.add_documents([make_chunk("draft", "original")])
    store.add_documents([make_chunk("published", "revised")], allow_update=True)

    assert store.get_node("part").ref_doc_id == "published"
    assert store.get_ref_doc_info("draft") is None
    pub_info = store.get_ref_doc_info("published")
    assert pub_info is not None
    assert pub_info.node_ids == ["part"]

    # Deleting the old source must not delete the moved node, even after persist/reload.
    persist_path = str(tmp_path / "docstore.json")
    store.persist(persist_path)
    reloaded = SimpleDocumentStore.from_persist_path(persist_path)
    reloaded.delete_ref_doc("draft", raise_error=False)
    assert reloaded.document_exists("part")
    assert reloaded.get_node("part").text == "revised"


def test_docstore_update_node_source_preserves_siblings_and_handles_source_removal() -> None:
    def make_chunk(source: Optional[str], text: str, node_id: str) -> TextNode:
        rels = (
            {NodeRelationship.SOURCE: RelatedNodeInfo(node_id=source)}
            if source is not None
            else {}
        )
        return TextNode(id_=node_id, text=text, relationships=rels)

    store = SimpleDocumentStore()
    store.add_documents(
        [
            make_chunk("draft", "original", "part"),
            make_chunk("draft", "sibling", "draft_sib"),
            make_chunk("published", "existing", "pub_sib"),
        ]
    )

    # Move "part" from "draft" to "published" while adding a new chunk to "draft" in one batch.
    store.add_documents(
        [
            make_chunk("published", "revised", "part"),
            make_chunk("draft", "new draft chunk", "draft_new"),
        ],
        allow_update=True,
    )

    draft_info = store.get_ref_doc_info("draft")
    pub_info = store.get_ref_doc_info("published")
    assert draft_info is not None
    assert draft_info.node_ids == ["draft_sib", "draft_new"]
    assert pub_info is not None
    assert pub_info.node_ids == ["pub_sib", "part"]

    store.delete_ref_doc("draft", raise_error=False)
    assert store.document_exists("part")
    assert not store.document_exists("draft_sib")
    assert not store.document_exists("draft_new")

    # Updating a node to have no source also removes it from its previous ref_doc.
    store.add_documents([make_chunk(None, "detached", "part")], allow_update=True)
    pub_info = store.get_ref_doc_info("published")
    assert pub_info is not None
    assert pub_info.node_ids == ["pub_sib"]
    store.delete_ref_doc("published", raise_error=False)
    assert store.document_exists("part")


@pytest.mark.asyncio
async def test_docstore_async_update_node_source_removes_stale_ref_doc_link() -> None:
    def make_chunk(source: str, text: str, node_id: str = "part") -> TextNode:
        return TextNode(
            id_=node_id,
            text=text,
            relationships={NodeRelationship.SOURCE: RelatedNodeInfo(node_id=source)},
        )

    store = SimpleDocumentStore()
    await store.async_add_documents(
        [make_chunk("draft", "original", "part"), make_chunk("draft", "sib", "sib")]
    )
    await store.async_add_documents(
        [make_chunk("published", "revised", "part")], allow_update=True
    )

    draft_info = await store.aget_ref_doc_info("draft")
    pub_info = await store.aget_ref_doc_info("published")
    assert draft_info is not None
    assert draft_info.node_ids == ["sib"]
    assert pub_info is not None
    assert pub_info.node_ids == ["part"]

    await store.adelete_ref_doc("draft", raise_error=False)
    assert await store.adocument_exists("part")
    assert not await store.adocument_exists("sib")

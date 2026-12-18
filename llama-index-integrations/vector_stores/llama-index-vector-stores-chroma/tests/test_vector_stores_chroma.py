from dataclasses import dataclass
from typing import Any, Dict, Optional

from llama_index.core.schema import ImageNode, TextNode
from llama_index.core.vector_stores.types import BasePydanticVectorStore
from llama_index.core.vector_stores.utils import node_to_metadata_dict
from llama_index.vector_stores.chroma import ChromaVectorStore


def test_class():
    names_of_base_classes = [b.__name__ for b in ChromaVectorStore.__mro__]
    assert BasePydanticVectorStore.__name__ in names_of_base_classes


@dataclass
class _FakeChromaCollection:
    query_payload: Optional[Dict[str, Any]] = None
    get_payload: Optional[Dict[str, Any]] = None
    added: Optional[Dict[str, Any]] = None

    def add(self, **kwargs: Any) -> None:
        self.added = kwargs

    def query(self, **kwargs: Any) -> Dict[str, Any]:
        if self.query_payload is None:
            raise AssertionError("query_payload not provided")
        return self.query_payload

    def get(self, **kwargs: Any) -> Dict[str, Any]:
        if self.get_payload is None:
            raise AssertionError("get_payload not provided")
        return self.get_payload


def _build_metadata(node: ImageNode) -> Dict[str, Any]:
    metadata = node_to_metadata_dict(node, remove_text=True, flat_metadata=True)
    # Mimic ChromaVectorStore.add: drop None values (Chroma rejects them)
    return {key: value for key, value in metadata.items() if value is not None}


def test_query_rehydrates_image_nodes_with_missing_documents() -> None:
    node = ImageNode(
        text="",
        image_url="http://example.com/image.png",
        id_="image-node-id",
        embedding=[0.1, 0.2, 0.3],
    )
    metadata = _build_metadata(node)
    fake_collection = _FakeChromaCollection(
        query_payload={
            "ids": [[node.node_id]],
            "documents": [[None]],
            "metadatas": [[metadata]],
            "distances": [[0.0]],
        }
    )
    store = ChromaVectorStore(chroma_collection=fake_collection)

    result = store._query(
        query_embeddings=[0.1, 0.2, 0.3],
        n_results=1,
        where={},
    )

    assert result.nodes is not None
    assert isinstance(result.nodes[0], ImageNode)
    assert result.nodes[0].image_url == node.image_url


def test_get_handles_missing_document_text() -> None:
    node = ImageNode(
        text="",
        image_url="http://example.com/image.png",
        id_="image-node-id",
        embedding=[0.1, 0.2, 0.3],
    )
    metadata = _build_metadata(node)
    fake_collection = _FakeChromaCollection(
        get_payload={
            "ids": [node.node_id],
            "documents": [None],
            "metadatas": [metadata],
        }
    )
    store = ChromaVectorStore(chroma_collection=fake_collection)

    result = store._get(limit=1, where={})

    assert result.nodes is not None
    assert isinstance(result.nodes[0], ImageNode)
    assert result.nodes[0].image_url == node.image_url


def test_add_drops_none_metadata_instead_of_writing_empty_string() -> None:
    node = TextNode(
        text="hello",
        id_="none-metadata-node",
        embedding=[0.1, 0.2, 0.3],
        metadata={"owner": None, "empty": "", "name": "x"},
    )
    fake_collection = _FakeChromaCollection()
    store = ChromaVectorStore(chroma_collection=fake_collection)

    store.add([node])

    assert fake_collection.added is not None
    (metadata,) = fake_collection.added["metadatas"]
    # A null field must not be stored as "", or an owner == "" filter
    # would match it and owner != "" would miss it.
    assert "owner" not in metadata
    # A genuinely empty string is kept, and the original metadata
    # (None included) survives in _node_content for rehydration.
    assert metadata["empty"] == ""
    assert metadata["name"] == "x"
    assert '"owner": null' in metadata["_node_content"]

from unittest.mock import MagicMock

from llama_index.core.vector_stores.types import VectorStoreQuery
from llama_index.vector_stores.chroma import ChromaVectorStore


def test_chroma_empty_node_ids_returns_empty_and_deletes_nothing() -> None:
    collection = MagicMock()
    store = ChromaVectorStore(chroma_collection=collection)

    assert store.get_nodes(node_ids=[]) == []
    store.delete_nodes(node_ids=[])
    res = store.query(VectorStoreQuery(node_ids=[], query_embedding=[0.1, 0.2]))
    assert res.nodes == []
    assert res.ids == []
    collection.get.assert_not_called()
    collection.delete.assert_not_called()
    collection.query.assert_not_called()

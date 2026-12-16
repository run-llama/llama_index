from llama_index.core.schema import TextNode
from llama_index.core.vector_stores.types import (
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
    VectorStoreQuery,
)
from llama_index.vector_stores.milvus import MilvusVectorStore

IS_EMPTY_TENANT = MetadataFilters(
    filters=[MetadataFilter(key="tenant", value=None, operator=FilterOperator.IS_EMPTY)]
)


def _store(tmp_path):
    store = MilvusVectorStore(
        uri=str(tmp_path / "milvus.db"), dim=2, collection_name="is_empty"
    )
    tenants = {
        "missing": ...,
        "none": None,
        "empty": "",
        "empty_list": [],
        "alpha": "A",
        "zero": 0,
        "list": ["x"],
    }
    nodes = []
    for name, tenant in tenants.items():
        metadata = {"name": name}
        if tenant is not ...:
            metadata["tenant"] = tenant
        nodes.append(
            TextNode(id_=name, text=name, embedding=[1.0, 0.0], metadata=metadata)
        )
    store.add(nodes)
    return store


def test_is_empty_skips_labelled_rows(tmp_path):
    store = _store(tmp_path)
    result = store.query(
        VectorStoreQuery(
            query_embedding=[1.0, 0.0], similarity_top_k=10, filters=IS_EMPTY_TENANT
        )
    )
    assert sorted(result.ids) == ["empty", "empty_list", "missing", "none"]


def test_delete_with_is_empty_keeps_labelled_rows(tmp_path):
    store = _store(tmp_path)
    store.delete_nodes(filters=IS_EMPTY_TENANT)
    left = store.get_nodes(
        node_ids=["missing", "none", "empty", "empty_list", "alpha", "zero", "list"]
    )
    assert sorted(n.node_id for n in left) == ["alpha", "list", "zero"]

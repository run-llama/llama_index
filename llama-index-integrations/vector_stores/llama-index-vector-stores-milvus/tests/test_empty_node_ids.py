import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from llama_index.core.vector_stores.types import (
    MetadataFilter,
    MetadataFilters,
    VectorStoreQuery,
    VectorStoreQueryMode,
)
from llama_index.vector_stores.milvus import MilvusVectorStore


@pytest.fixture
def store():
    vector_store = MilvusVectorStore.model_construct(
        search_config={}, enable_sparse=True, dim=2
    )
    vector_store._milvusclient = Mock()
    vector_store._async_milvusclient = AsyncMock()
    vector_store.client.search.return_value = [[]]
    vector_store.aclient.search.return_value = [[]]
    vector_store.client.query.return_value = []
    vector_store.aclient.query.return_value = []
    return vector_store


@pytest.fixture(params=[True, False], ids=["with-filter", "without-filter"])
def filters(request):
    if request.param:
        return MetadataFilters(filters=[MetadataFilter(key="tenant", value="A")])
    return None


@pytest.mark.parametrize("is_async", [False, True])
def test_empty_delete_does_not_reach_backend(store, filters, is_async):
    if is_async:
        asyncio.run(store.adelete_nodes(node_ids=[], filters=filters))
        store.aclient.delete.assert_not_awaited()
    else:
        store.delete_nodes(node_ids=[], filters=filters)
        store.client.delete.assert_not_called()


@pytest.mark.parametrize("is_async", [False, True])
def test_empty_get_nodes_does_not_reach_backend(store, filters, is_async):
    if is_async:
        nodes = asyncio.run(store.aget_nodes(node_ids=[], filters=filters))
        store.aclient.query.assert_not_awaited()
    else:
        nodes = store.get_nodes(node_ids=[], filters=filters)
        store.client.query.assert_not_called()
    assert nodes == []


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize(
    "mode",
    [
        VectorStoreQueryMode.DEFAULT,
        VectorStoreQueryMode.MMR,
        VectorStoreQueryMode.SPARSE,
        VectorStoreQueryMode.TEXT_SEARCH,
        VectorStoreQueryMode.HYBRID,
    ],
)
def test_empty_query_does_not_reach_backend(store, filters, is_async, mode):
    query = VectorStoreQuery(
        query_embedding=[1.0, 0.0], node_ids=[], filters=filters, mode=mode
    )
    if is_async:
        result = asyncio.run(store.aquery(query))
        assert not store.aclient.mock_calls
    else:
        result = store.query(query)
        assert not store.client.mock_calls
    assert result.nodes == []
    assert result.ids == []
    assert result.similarities == []


@pytest.mark.parametrize("is_async", [False, True])
def test_none_and_nonempty_ids_keep_normal_search_behavior(store, is_async):
    filters = MetadataFilters(filters=[MetadataFilter(key="tenant", value="A")])
    query = VectorStoreQuery(query_embedding=[1.0, 0.0], filters=filters)
    if is_async:
        asyncio.run(store.aquery(query))
        unrestricted_filter = store.aclient.search.call_args.kwargs["filter"]
        query.node_ids = ["selected"]
        asyncio.run(store.aquery(query))
        restricted_filter = store.aclient.search.call_args.kwargs["filter"]
    else:
        store.query(query)
        unrestricted_filter = store.client.search.call_args.kwargs["filter"]
        query.node_ids = ["selected"]
        store.query(query)
        restricted_filter = store.client.search.call_args.kwargs["filter"]
    assert "tenant" in unrestricted_filter
    assert "selected" not in unrestricted_filter
    assert "tenant" in restricted_filter
    assert 'id in ["selected"]' in restricted_filter


@pytest.mark.parametrize("is_async", [False, True])
def test_none_ids_preserve_filter_only_delete(store, is_async):
    filters = MetadataFilters(filters=[MetadataFilter(key="tenant", value="A")])
    if is_async:
        asyncio.run(store.adelete_nodes(filters=filters))
        call = store.aclient.delete.call_args
    else:
        store.delete_nodes(filters=filters)
        call = store.client.delete.call_args
    assert "tenant" in call.kwargs["filter"]


@pytest.mark.parametrize("is_async", [False, True])
def test_nonempty_ids_preserve_get_nodes(store, is_async):
    if is_async:
        asyncio.run(store.aget_nodes(node_ids=["selected"]))
        call = store.aclient.query.call_args
    else:
        store.get_nodes(node_ids=["selected"])
        call = store.client.query.call_args
    assert call.kwargs["ids"] == ["selected"]

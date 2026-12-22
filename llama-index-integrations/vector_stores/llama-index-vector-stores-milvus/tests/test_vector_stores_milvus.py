from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from llama_index.core.vector_stores.types import (
    FilterCondition,
    MetadataFilter,
    MetadataFilters,
)

from llama_index.vector_stores.milvus import MilvusVectorStore

OR_FILTERS = MetadataFilters(
    filters=[
        MetadataFilter(key="author", value="ada"),
        MetadataFilter(key="year", value=2020),
    ],
    condition=FilterCondition.OR,
)


@pytest.fixture
def store():
    with (
        patch("llama_index.vector_stores.milvus.base.MilvusClient") as client_cls,
        patch("llama_index.vector_stores.milvus.base.AsyncMilvusClient") as aclient_cls,
    ):
        client_cls.return_value.list_collections.return_value = []
        aclient_cls.return_value.delete = AsyncMock()
        yield MilvusVectorStore(
            uri="http://localhost:19530", dim=2, use_async_client=True
        )


def _filter(client: MagicMock) -> str:
    return client.delete.call_args.kwargs["filter"]


def test_delete_nodes_ands_node_ids_with_or_filters(store):
    store.delete_nodes(node_ids=["n1"], filters=OR_FILTERS)

    assert (
        _filter(store.client) == "(id in ['n1'] and (author == 'ada' or year == 2020))"
    )


@pytest.mark.asyncio
async def test_adelete_nodes_ands_node_ids_with_or_filters(store):
    await store.adelete_nodes(node_ids=["n1"], filters=OR_FILTERS)

    assert (
        _filter(store.aclient) == "(id in ['n1'] and (author == 'ada' or year == 2020))"
    )


def test_delete_nodes_by_ids_or_filters_alone(store):
    store.delete_nodes(node_ids=["n1", "n2"])
    assert _filter(store.client) == "id in ['n1', 'n2']"

    store.delete_nodes(filters=OR_FILTERS)
    assert _filter(store.client) == "(author == 'ada' or year == 2020)"


def test_delete_nodes_does_not_change_the_callers_filters(store):
    store.delete_nodes(node_ids=["n1"], filters=OR_FILTERS)

    assert len(OR_FILTERS.filters) == 2


def test_add_inserts_each_node_with_its_id_text_and_embedding(store):
    from llama_index.core.schema import TextNode

    ids = store.add(
        [
            TextNode(id_="n1", text="one", embedding=[1.0, 0.0]),
            TextNode(id_="n2", text="two", embedding=[0.0, 1.0]),
        ]
    )

    assert ids == ["n1", "n2"]
    _, rows = store.client.insert.call_args.args
    assert [(r["id"], r["text"], r["embedding"]) for r in rows] == [
        ("n1", "one", [1.0, 0.0]),
        ("n2", "two", [0.0, 1.0]),
    ]


def test_query_ands_filters_with_node_ids_and_parses_hits(store):
    from llama_index.core.vector_stores.types import VectorStoreQuery

    store.client.search.return_value = [
        [{"id": "n1", "distance": 0.5, "entity": {"text": "one"}}]
    ]

    result = store.query(
        VectorStoreQuery(
            query_embedding=[1.0, 0.0],
            similarity_top_k=1,
            filters=OR_FILTERS,
            node_ids=["n1"],
        )
    )

    assert (
        store.client.search.call_args.kwargs["filter"]
        == "(author == 'ada' or year == 2020) and id in [\"n1\"]"
    )
    assert result.ids == ["n1"]
    assert result.similarities == [0.5]
    assert result.nodes[0].get_content() == "one"


def test_delete_removes_the_nodes_of_a_document(store):
    store.client.query.return_value = [{"id": "n1"}, {"id": "n2"}]

    store.delete("doc-1")

    assert store.client.query.call_args.kwargs["filter"] == 'doc_id in ["doc-1"]'
    assert store.client.delete.call_args.kwargs["pks"] == ["n1", "n2"]


def test_get_nodes_by_ids(store):
    store.client.query.return_value = [
        {"id": "n1", "text": "one", "embedding": [1.0, 0.0]}
    ]

    nodes = store.get_nodes(node_ids=["n1"])

    assert store.client.query.call_args.kwargs["ids"] == ["n1"]
    assert [(n.get_content(), n.embedding) for n in nodes] == [("one", [1.0, 0.0])]
    with pytest.raises(ValueError):
        store.get_nodes(node_ids=["n1"], filters=OR_FILTERS)


@pytest.mark.asyncio
async def test_async_add_inserts_through_the_async_client(store):
    from llama_index.core.schema import TextNode

    store.aclient.insert = AsyncMock()

    ids = await store.async_add([TextNode(id_="n1", text="one", embedding=[1.0, 0.0])])

    assert ids == ["n1"]
    _, rows = store.aclient.insert.call_args.args
    assert [r["id"] for r in rows] == ["n1"]


@pytest.mark.parametrize(
    ("operator", "value", "expected"),
    [
        ("nin", ["a"], "tag not in ['a']"),
        ("contains", "a", "array_contains(tag, 'a')"),
        ("any", ["a"], "array_contains_any(tag, ['a'])"),
        ("all", ["a"], "array_contains_all(tag, ['a'])"),
        ("text_match", "a", "tag like 'a%'"),
        ("is_empty", None, "array_length(tag) == 0"),
        (">=", 2, "tag >= 2"),
    ],
)
def test_filter_operators(store, operator, value, expected):
    store.delete_nodes(
        filters=MetadataFilters(
            filters=[MetadataFilter(key="tag", value=value, operator=operator)]
        )
    )

    assert _filter(store.client) == expected

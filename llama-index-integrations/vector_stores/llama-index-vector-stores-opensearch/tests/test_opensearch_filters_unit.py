from unittest.mock import AsyncMock, MagicMock

import pytest

from llama_index.core.vector_stores.types import (
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
    VectorStoreQuery,
    VectorStoreQueryMode,
)
from llama_index.vector_stores.opensearch.base import (
    OpensearchVectorClient,
    OpensearchVectorStore,
)


def _make_client() -> OpensearchVectorClient:
    return OpensearchVectorClient(
        endpoint="http://localhost:9200",
        index="test-index",
        dim=4,
        os_client=MagicMock(),
    )


def test_parse_filter_text_match_uses_match_query() -> None:
    client = _make_client()
    flt = MetadataFilter(
        key="name",
        value="John Doe",
        operator=FilterOperator.TEXT_MATCH,
    )

    parsed = client._parse_filter(flt)

    assert parsed == {
        "match": {"metadata.name": {"query": "John Doe", "fuzziness": "AUTO"}}
    }


def test_parse_filter_text_match_insensitive_uses_match_query() -> None:
    client = _make_client()
    flt = MetadataFilter(
        key="name",
        value="john doe",
        operator=FilterOperator.TEXT_MATCH_INSENSITIVE,
    )

    parsed = client._parse_filter(flt)

    assert parsed == {
        "match": {"metadata.name": {"query": "john doe", "fuzziness": "AUTO"}}
    }


@pytest.fixture
def query_store() -> tuple[OpensearchVectorStore, MagicMock, MagicMock]:
    os_client = MagicMock()
    os_client.info.return_value = {"version": {"number": "2.19.0"}}
    os_client.search.return_value = {"hits": {"hits": []}}
    os_async_client = MagicMock()
    os_async_client.info = AsyncMock(return_value=os_client.info.return_value)
    os_async_client.indices.get = AsyncMock()
    os_async_client.search = AsyncMock(return_value=os_client.search.return_value)
    store = OpensearchVectorStore(
        OpensearchVectorClient(
            endpoint="http://localhost:9200",
            index="test-index",
            dim=4,
            search_pipeline="test-pipeline",
            os_client=os_client,
            os_async_client=os_async_client,
        )
    )
    return store, os_client, os_async_client


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    "mode",
    [
        VectorStoreQueryMode.DEFAULT,
        VectorStoreQueryMode.TEXT_SEARCH,
        VectorStoreQueryMode.HYBRID,
    ],
)
@pytest.mark.parametrize(
    ("condition", "clause"),
    [
        (FilterCondition.AND, "must"),
        (FilterCondition.OR, "should"),
        (FilterCondition.NOT, "must_not"),
    ],
)
async def test_query_filter_conditions(
    query_store: tuple[OpensearchVectorStore, MagicMock, MagicMock],
    use_async: bool,
    mode: VectorStoreQueryMode,
    condition: FilterCondition,
    clause: str,
) -> None:
    store, os_client, os_async_client = query_store
    query = VectorStoreQuery(
        mode=mode,
        query_str="needle",
        query_embedding=[1.0, 0.0, 0.0, 0.0],
        similarity_top_k=10,
        filters=MetadataFilters(
            filters=[
                MetadataFilter(key="status", value="hidden"),
                MetadataFilters(
                    filters=[
                        MetadataFilter(key="year", value=2025),
                        MetadataFilter(key="year", value=2026),
                    ],
                    condition=FilterCondition.OR,
                ),
            ],
            condition=condition,
        ),
    )

    if use_async:
        await store.aquery(query)
        search = os_async_client.search
    else:
        store.query(query)
        search = os_client.search

    search.assert_called_once()
    request = search.call_args.kwargs["body"]["query"]
    expected = [
        {
            "bool": {
                clause: [
                    {"term": {"metadata.status.keyword": "hidden"}},
                    {
                        "bool": {
                            "should": [
                                {"term": {"metadata.year": 2025}},
                                {"term": {"metadata.year": 2026}},
                            ]
                        }
                    },
                ]
            }
        }
    ]
    if mode == VectorStoreQueryMode.TEXT_SEARCH:
        assert request["bool"]["filter"] == expected
    elif mode == VectorStoreQueryMode.HYBRID:
        lexical, vector = request["hybrid"]["queries"]
        assert lexical["bool"]["filter"] == expected
        assert vector["knn"]["embedding"]["filter"]["bool"]["filter"] == expected
    else:
        assert request["knn"]["embedding"]["filter"]["bool"]["filter"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_query_nested_not_filters(
    query_store: tuple[OpensearchVectorStore, MagicMock, MagicMock], use_async: bool
) -> None:
    store, os_client, os_async_client = query_store
    query = VectorStoreQuery(
        mode=VectorStoreQueryMode.TEXT_SEARCH,
        query_str="needle",
        filters=MetadataFilters(
            filters=[
                MetadataFilter(key="year", value=2026),
                MetadataFilters(
                    filters=[MetadataFilter(key="status", value="hidden")],
                    condition=FilterCondition.NOT,
                ),
            ],
        ),
    )
    if use_async:
        await store.aquery(query)
        search = os_async_client.search
    else:
        store.query(query)
        search = os_client.search

    assert search.call_args.kwargs["body"]["query"]["bool"]["filter"] == [
        {
            "bool": {
                "must": [
                    {"term": {"metadata.year": 2026}},
                    {
                        "bool": {
                            "must_not": [
                                {"term": {"metadata.status.keyword": "hidden"}}
                            ]
                        }
                    },
                ]
            }
        }
    ]

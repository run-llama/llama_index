from llama_index.core.vector_stores.types import (
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
)
from llama_index.vector_stores.milvus.base import _filters_with_node_ids, _to_milvus_filter
from llama_index.vector_stores.milvus.utils import parse_standard_filters


def test_not_condition_negates_single_filter():
    filters = MetadataFilters(
        filters=[MetadataFilter(key="tenant", value="B")],
        condition=FilterCondition.NOT,
    )
    assert parse_standard_filters(filters)[1] == "not (tenant == 'B')"


def test_not_condition_matches_none_of_the_filters():
    filters = MetadataFilters(
        filters=[
            MetadataFilter(key="tenant", value="B"),
            MetadataFilter(key="role", value="user"),
        ],
        condition=FilterCondition.NOT,
    )
    assert (
        parse_standard_filters(filters)[1]
        == "not (tenant == 'B' or role == 'user')"
    )


def test_nested_not_condition_keeps_negation():
    filters = MetadataFilters(
        filters=[
            MetadataFilter(key="tenant", value="A"),
            MetadataFilters(
                filters=[MetadataFilter(key="role", value="user")],
                condition=FilterCondition.NOT,
            ),
        ],
        condition=FilterCondition.AND,
    )
    assert (
        parse_standard_filters(filters)[1]
        == "tenant == 'A' and (not (role == 'user'))"
    )


def test_delete_node_ids_are_anded_outside_not_group():
    filters = MetadataFilters(
        filters=[MetadataFilter(key="tenant", value="B")],
        condition=FilterCondition.NOT,
    )
    combined = _filters_with_node_ids(filters, ["node-1"])
    assert _to_milvus_filter(combined) == "((not (tenant == 'B')) and id in ['node-1'])"


def test_and_condition_unchanged():
    filters = MetadataFilters(
        filters=[MetadataFilter(key="tenant", value="A")],
        condition=FilterCondition.AND,
    )
    assert parse_standard_filters(filters)[1] == "tenant == 'A'"

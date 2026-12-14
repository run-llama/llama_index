from llama_index.core.vector_stores.types import (
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
)
from llama_index.vector_stores.milvus.utils import parse_standard_filters


def test_ne_includes_missing_or_null_key() -> None:
    """NE must match records without the key, like build_metadata_filter_fn (#24865)."""
    _, expr = parse_standard_filters(
        MetadataFilters(
            filters=[
                MetadataFilter(key="tenant", value="B", operator=FilterOperator.NE)
            ]
        )
    )
    assert expr == "(tenant != 'B' or tenant is null)"


def test_nin_includes_missing_or_null_key() -> None:
    """NIN must match records without the key, like build_metadata_filter_fn (#24865)."""
    _, expr = parse_standard_filters(
        MetadataFilters(
            filters=[
                MetadataFilter(
                    key="tenant", value=["B", "C"], operator=FilterOperator.NIN
                )
            ]
        )
    )
    assert expr == "(tenant not in ['B', 'C'] or tenant is null)"


def test_ne_combined_with_and_keeps_parentheses() -> None:
    _, expr = parse_standard_filters(
        MetadataFilters(
            filters=[
                MetadataFilter(key="tenant", value="B", operator=FilterOperator.NE),
                MetadataFilter(key="kind", value="doc", operator=FilterOperator.EQ),
            ],
            condition=FilterCondition.AND,
        )
    )
    assert expr == "(tenant != 'B' or tenant is null) and kind == 'doc'"


def test_eq_unchanged() -> None:
    _, expr = parse_standard_filters(
        MetadataFilters(
            filters=[
                MetadataFilter(key="tenant", value="B", operator=FilterOperator.EQ)
            ]
        )
    )
    assert expr == "tenant == 'B'"

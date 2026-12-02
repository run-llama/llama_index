"""
Regression tests for Milvus filter expression injection (issue #24631).

`parse_standard_filters` interpolates filter keys and TEXT_MATCH values into
Milvus expressions. Crafted input must not be able to close the literal or
take over the expression with a trailing `or`.
"""

from llama_index.core.vector_stores.types import (
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
)
from llama_index.vector_stores.milvus.utils import (
    parse_filter_value,
    parse_standard_filters,
)


def _expr(filters: MetadataFilters) -> str:
    return parse_standard_filters(filters)[1]


def test_text_match_value_escapes_single_quotes():
    filters = MetadataFilters(
        filters=[
            MetadataFilter(key="content", value="x' or '1'=='1", operator=FilterOperator.TEXT_MATCH)
        ]
    )

    expr = _expr(filters)

    # every injected quote is backslash-escaped inside one literal
    assert expr == "(content like 'x\\' or \\'1\\'==\\'1%')"


def test_text_match_value_escapes_trailing_backslash_before_quote():
    filters = MetadataFilters(
        filters=[
            MetadataFilter(key="content", value="path\\", operator=FilterOperator.TEXT_MATCH)
        ]
    )

    assert "path\\\\%" in _expr(filters)


def test_string_values_escape_backslashes_before_quotes():
    filters = MetadataFilters(
        filters=[
            MetadataFilter(key="content", value="a\\' or '1'=='1", operator=FilterOperator.EQ)
        ]
    )

    expr = _expr(filters)
    assert expr == "(content == 'a\\\\\\' or \\'1\\'==\\'1')"


def test_filter_key_quotes_are_neutralized():
    filters = MetadataFilters(
        filters=[
            MetadataFilter(key="a' or '1'=='1", value="x", operator=FilterOperator.EQ)
        ]
    )

    expr = _expr(filters)
    # the attempted breakout becomes a (harmless) malformed field name
    assert expr == "(a\\' or \\'1\\'==\\'1 == 'x')"


def test_clauses_are_parenthesized_so_or_cannot_take_over():
    filters = MetadataFilters(
        condition="and",
        filters=[
            MetadataFilter(key="tenant", value="t1", operator=FilterOperator.EQ),
            MetadataFilter(key="content", value="x' or '1'=='1", operator=FilterOperator.TEXT_MATCH),
        ],
    )

    expr = _expr(filters)

    assert expr.startswith("(tenant")
    # each clause is its own parenthesized group; no bare trailing ` or `
    assert ") and (" in expr
    assert expr.endswith(")")


def test_normal_filters_keep_working():
    filters = MetadataFilters(
        condition="and",
        filters=[
            MetadataFilter(key="tenant", value="t1", operator=FilterOperator.EQ),
            MetadataFilter(key="count", value=3, operator=FilterOperator.GTE),
            MetadataFilter(key="tags", value="a", operator=FilterOperator.CONTAINS),
        ],
    )

    expr = _expr(filters)
    assert "(tenant == 't1')" in expr
    assert "(count >= 3)" in expr
    assert "(array_contains(tags, 'a'))" in expr


def test_parse_filter_value_text_match_escapes():
    assert parse_filter_value("it'", True) == "'it\\'%'"
    assert parse_filter_value("it\\", True) == "'it\\\\%'"
    assert parse_filter_value("it", False) == "'it'"

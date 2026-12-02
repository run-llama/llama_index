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
import pytest
from llama_index.vector_stores.milvus.utils import (
    parse_filter_value,
    parse_standard_filters,
)


def _expr(filters: MetadataFilters) -> str:
    return parse_standard_filters(filters)[1]


def test_text_match_value_escapes_single_quotes():
    filters = MetadataFilters(
        filters=[
            MetadataFilter(
                key="content", value="x' or '1'=='1", operator=FilterOperator.TEXT_MATCH
            )
        ]
    )

    expr = _expr(filters)

    # every injected quote is backslash-escaped inside one literal
    assert expr == "(content like 'x\\' or \\'1\\'==\\'1%')"


def test_text_match_value_escapes_trailing_backslash_before_quote():
    filters = MetadataFilters(
        filters=[
            MetadataFilter(
                key="content", value="path\\", operator=FilterOperator.TEXT_MATCH
            )
        ]
    )

    assert "path\\\\%" in _expr(filters)


def test_string_values_escape_backslashes_before_quotes():
    filters = MetadataFilters(
        filters=[
            MetadataFilter(
                key="content", value="a\\' or '1'=='1", operator=FilterOperator.EQ
            )
        ]
    )

    expr = _expr(filters)
    assert expr == "(content == 'a\\\\\\' or \\'1\\'==\\'1')"


def test_filter_key_with_quotes_is_rejected():
    filters = MetadataFilters(
        filters=[
            MetadataFilter(key="a' or '1'=='1", value="x", operator=FilterOperator.EQ)
        ]
    )

    # keys are interpolated unquoted, so escaping cannot make them safe;
    # validation must fail closed instead
    with pytest.raises(ValueError, match="Invalid Milvus filter key"):
        _expr(filters)


def test_filter_key_breaking_out_with_parentheses_is_rejected():
    # a key that closes the clause with `)` and reopens one with `(` needs
    # no quotes at all: `(tenant == 't1') and (1 == 1) or (tenant == 't2')`
    filters = MetadataFilters(
        condition="and",
        filters=[
            MetadataFilter(key="tenant", value="t1", operator=FilterOperator.EQ),
            MetadataFilter(
                key="1 == 1) or (tenant", value="t2", operator=FilterOperator.EQ
            ),
        ],
    )

    with pytest.raises(ValueError, match="Invalid Milvus filter key"):
        _expr(filters)


def test_filter_key_subscripts_still_work():
    filters = MetadataFilters(
        filters=[
            MetadataFilter(key='$meta["a"]', value="x", operator=FilterOperator.EQ),
            MetadataFilter(key="meta[0]", value=3, operator=FilterOperator.EQ),
        ]
    )

    expr = _expr(filters)
    assert "($meta[\"a\"] == 'x')" in expr
    assert "(meta[0] == 3)" in expr


def test_clauses_are_parenthesized_so_or_cannot_take_over():
    filters = MetadataFilters(
        condition="and",
        filters=[
            MetadataFilter(key="tenant", value="t1", operator=FilterOperator.EQ),
            MetadataFilter(
                key="content", value="x' or '1'=='1", operator=FilterOperator.TEXT_MATCH
            ),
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

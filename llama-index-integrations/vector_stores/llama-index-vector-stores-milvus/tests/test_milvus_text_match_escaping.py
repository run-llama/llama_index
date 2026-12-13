"""Regression tests for Milvus TEXT_MATCH wildcard escaping (issue #24895).

``FilterOperator.TEXT_MATCH`` is a literal substring match in
llama-index-core, so ``%`` and ``_`` in the value must not act as LIKE
wildcards in the Milvus expression. Escapes are doubled so the backslash
survives Milvus string-literal unescaping and reaches the LIKE pattern.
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


def test_text_match_escapes_underscore():
    assert parse_filter_value("team_1", is_text_match=True) == r"'team\\_1%'"


def test_text_match_escapes_percent():
    assert parse_filter_value("%", is_text_match=True) == r"'\\%%'"
    assert parse_filter_value("100%", is_text_match=True) == r"'100\\%%'"


def test_text_match_escapes_backslash():
    assert parse_filter_value(r"a\b", is_text_match=True) == r"'a\\\\b%'"
    assert parse_filter_value(r"\%", is_text_match=True) == r"'\\\\\\%%'"


def test_text_match_escapes_single_quote():
    assert parse_filter_value("O'Reilly", is_text_match=True) == r"'O\'Reilly%'"


def test_text_match_plain_value_unchanged():
    assert parse_filter_value("EMEA", is_text_match=True) == "'EMEA%'"


def test_parse_standard_filters_text_match_escapes_wildcards():
    filters = MetadataFilters(
        filters=[
            MetadataFilter(
                key="group",
                value="team_1",
                operator=FilterOperator.TEXT_MATCH,
            )
        ]
    )
    clauses, expr = parse_standard_filters(filters)
    assert clauses == [r"group like 'team\\_1%'"]
    assert expr == r"group like 'team\\_1%'"

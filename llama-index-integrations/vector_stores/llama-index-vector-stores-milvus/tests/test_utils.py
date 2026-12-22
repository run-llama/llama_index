from llama_index.core.vector_stores.types import (
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
)
from llama_index.vector_stores.milvus.utils import (
    parse_filter_value,
    parse_standard_filters,
)


def test_parse_filter_value_text_match_uses_substring_pattern():
    assert parse_filter_value("EMEA", is_text_match=True) == "'%EMEA%'"


def test_parse_filter_value_text_match_escapes_single_quotes():
    assert parse_filter_value("O'Reilly", is_text_match=True) == r"'%O\'Reilly%'"


def test_parse_standard_filters_text_match_builds_infix_like():
    filters = MetadataFilters(
        filters=[
            MetadataFilter(
                key="department",
                value="EMEA",
                operator=FilterOperator.TEXT_MATCH,
            )
        ]
    )
    clauses, expr = parse_standard_filters(filters)
    assert clauses == ["department like '%EMEA%'"]
    assert expr == "department like '%EMEA%'"

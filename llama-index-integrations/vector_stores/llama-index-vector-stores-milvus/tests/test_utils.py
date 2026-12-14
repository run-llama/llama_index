from llama_index.core.vector_stores.types import (
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
)
from llama_index.vector_stores.milvus.utils import (
    parse_filter_value,
    parse_standard_filters,
)


def test_text_match_is_substring_not_prefix():
    # TEXT_MATCH is a substring match in llama-index-core, so the Milvus
    # LIKE pattern must be wrapped on both sides.
    assert parse_filter_value("EMEA", is_text_match=True) == r"r'%EMEA%'"


def test_text_match_escapes_like_wildcards():
    # % and _ in the value are literal characters, not wildcards.
    assert parse_filter_value("team_1", is_text_match=True) == r"r'%team\_1%'"
    assert parse_filter_value("%", is_text_match=True) == r"r'%\%%'"
    assert parse_filter_value(r"a\b", is_text_match=True) == r"r'%a\\b%'"


def test_text_match_with_quotes():
    assert parse_filter_value("o'clock", is_text_match=True) == 'r"%o\'clock%"'
    assert parse_filter_value('say "hi"', is_text_match=True) == r"""r'%say "hi"%'"""
    both = parse_filter_value("a'b\"c_d", is_text_match=True)
    assert both == r"""'%a\'b"c\\_d%'"""


def test_parse_standard_filters_text_match():
    filters = MetadataFilters(
        filters=[
            MetadataFilter(
                key="department", value="EMEA", operator=FilterOperator.TEXT_MATCH
            )
        ]
    )
    _, expression = parse_standard_filters(filters)
    assert expression == r"department like r'%EMEA%'"

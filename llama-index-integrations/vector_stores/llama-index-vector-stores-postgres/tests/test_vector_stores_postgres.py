import pytest

from llama_index.core.vector_stores.types import (
    BasePydanticVectorStore,
    FilterOperator,
    MetadataFilter,
)
from llama_index.vector_stores.postgres import PGVectorStore


def test_class():
    names_of_base_classes = [b.__name__ for b in PGVectorStore.__mro__]
    assert BasePydanticVectorStore.__name__ in names_of_base_classes


def _make_store() -> PGVectorStore:
    """Build a store without touching a database (no setup, lazy engine)."""
    return PGVectorStore.from_params(
        host="127.0.0.1",
        port="5432",
        database="unused",
        user="unused",
        password="unused",
        table_name="unused",
        embed_dim=2,
        perform_setup=False,
    )


@pytest.mark.parametrize(
    "operator",
    [FilterOperator.TEXT_MATCH, FilterOperator.TEXT_MATCH_INSENSITIVE],
)
@pytest.mark.parametrize(
    ("value", "expected_literal"),
    [
        # "_" must be escaped, otherwise it matches any single character
        ("a_b", "'%a\\_b%'"),
        # "%" must be escaped, otherwise it matches any sequence of characters
        ("100%", "'%100\\%%'"),
        # a literal backslash must be doubled, otherwise it escapes the next character
        ("a\\b", "'%a\\\\b%'"),
        # values without metacharacters are unchanged
        ("plain", "'%plain%'"),
        ("", "'%%'"),
    ],
)
def test_text_match_escapes_like_metacharacters(
    operator: FilterOperator, value: str, expected_literal: str
) -> None:
    """TEXT_MATCH matches its value literally instead of treating it as a LIKE pattern."""
    clause = _make_store()._build_filter_clause(
        MetadataFilter(key="tag", value=value, operator=operator)
    )

    assert expected_literal in str(clause)


@pytest.mark.parametrize(
    ("operator", "sql_operator"),
    [
        (FilterOperator.TEXT_MATCH, "LIKE"),
        (FilterOperator.TEXT_MATCH_INSENSITIVE, "ILIKE"),
    ],
)
def test_text_match_keeps_key_and_sql_operator(
    operator: FilterOperator, sql_operator: str
) -> None:
    """Escaping the value must not change the column, the key or the SQL operator."""
    clause = _make_store()._build_filter_clause(
        MetadataFilter(key="tag", value="a_b", operator=operator)
    )

    sql = str(clause)

    assert sql.startswith("metadata_->>'tag' ")
    assert f" {sql_operator} " in sql

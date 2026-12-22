import pytest

from llama_index.core.vector_stores.types import (
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
)
from llama_index.vector_stores.milvus.base import _to_milvus_filter


@pytest.mark.parametrize(
    ("operator", "value", "expected"),
    [
        (FilterOperator.NE, "b", "(tenant != 'b' or tenant is null)"),
        (FilterOperator.NIN, ["b"], "(tenant not in ['b'] or tenant is null)"),
    ],
)
def test_negated_filters_keep_rows_without_the_key(operator, value, expected) -> None:
    filters = MetadataFilters(
        filters=[MetadataFilter(key="tenant", value=value, operator=operator)]
    )

    assert _to_milvus_filter(filters) == expected

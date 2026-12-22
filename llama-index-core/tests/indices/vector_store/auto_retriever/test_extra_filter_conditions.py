"""Reject unsupported extra-filter logic instead of silently changing its meaning."""

from typing import Optional

import pytest
from pytest_mock import MockerFixture

from llama_index.core.embeddings import MockEmbedding
from llama_index.core.indices.vector_store import VectorStoreIndex
from llama_index.core.indices.vector_store.retrievers.auto_retriever import (
    VectorIndexAutoRetriever,
)
from llama_index.core.llms import MockLLM
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores.types import (
    FilterCondition,
    MetadataFilter,
    MetadataFilters,
    VectorStoreInfo,
)


@pytest.fixture()
def vector_index() -> VectorStoreIndex:
    return VectorStoreIndex(
        [
            TextNode(text="Included document", metadata={"kind": "included"}),
            TextNode(text="Excluded document", metadata={"kind": "excluded"}),
        ],
        embed_model=MockEmbedding(embed_dim=2),
    )


@pytest.mark.parametrize("condition", [FilterCondition.OR, FilterCondition.NOT])
def test_auto_retriever_rejects_unsupported_extra_filter_conditions(
    vector_index: VectorStoreIndex, condition: FilterCondition
) -> None:
    with pytest.raises(
        ValueError, match=f"extra_filters cannot be {condition.value.upper()} condition"
    ):
        VectorIndexAutoRetriever(
            vector_index,
            VectorStoreInfo(content_info="Documents", metadata_info=[]),
            llm=MockLLM(),
            extra_filters=MetadataFilters(
                filters=[MetadataFilter(key="kind", value="included")],
                condition=condition,
            ),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("condition", [FilterCondition.AND, None])
@pytest.mark.parametrize("use_async", [False, True])
async def test_auto_retriever_keeps_supported_extra_filters(
    vector_index: VectorStoreIndex,
    mocker: MockerFixture,
    condition: Optional[FilterCondition],
    use_async: bool,
) -> None:
    output = '{"query": "documents", "filters": []}'
    mocker.patch.object(MockLLM, "predict", return_value=output)
    mocker.patch.object(MockLLM, "apredict", return_value=output)
    retriever = VectorIndexAutoRetriever(
        vector_index,
        VectorStoreInfo(content_info="Documents", metadata_info=[]),
        llm=MockLLM(),
        extra_filters=MetadataFilters(
            filters=[MetadataFilter(key="kind", value="included")],
            condition=condition,
        ),
    )

    result = (
        await retriever.aretrieve("query") if use_async else retriever.retrieve("query")
    )

    assert len(result) == 1
    assert result[0].metadata["kind"] == "included"

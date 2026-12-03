"""Regressions for the automatic retriever's documented result cap."""

import json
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
from llama_index.core.vector_stores.types import VectorStoreInfo


@pytest.fixture()
def vector_index() -> VectorStoreIndex:
    return VectorStoreIndex(
        [TextNode(text=f"Document {i}") for i in range(6)],
        embed_model=MockEmbedding(embed_dim=2),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    ("query", "top_k", "similarity_top_k", "empty_query_top_k", "expected"),
    [
        ("documents", None, 6, 6, 2),
        ("documents", 0, 6, 6, 2),
        ("documents", -1, 6, 6, 2),
        ("", 0, 6, 6, 2),
        ("", -1, 6, 6, 2),
        ("", 10, 6, 10, 2),
        ("", None, 6, 6, 2),
        ("documents", 1, 6, 6, 1),
        ("documents", 10, 6, 6, 2),
        ("documents", None, 1, 6, 1),
        ("", None, 6, 1, 1),
        ("", None, 1, None, 1),
    ],
)
async def test_auto_retriever_always_caps_top_k(
    vector_index: VectorStoreIndex,
    mocker: MockerFixture,
    use_async: bool,
    query: str,
    top_k: Optional[int],
    similarity_top_k: int,
    empty_query_top_k: Optional[int],
    expected: int,
) -> None:
    output = json.dumps({"query": query, "filters": [], "top_k": top_k})
    mocker.patch.object(MockLLM, "predict", return_value=output)
    mocker.patch.object(MockLLM, "apredict", return_value=output)
    retriever = VectorIndexAutoRetriever(
        vector_index,
        VectorStoreInfo(content_info="Documents", metadata_info=[]),
        llm=MockLLM(),
        max_top_k=2,
        similarity_top_k=similarity_top_k,
        empty_query_top_k=empty_query_top_k,
        default_empty_query_vector=[0.5, 0.5],
    )

    results = (
        await retriever.aretrieve("query") if use_async else retriever.retrieve("query")
    )

    assert len(results) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_auto_retriever_caps_parse_fallback(
    vector_index: VectorStoreIndex, mocker: MockerFixture, use_async: bool
) -> None:
    # Valid JSON with an invalid query-spec schema takes the default-parameter path.
    mocker.patch.object(MockLLM, "predict", return_value='{"filters": []}')
    mocker.patch.object(MockLLM, "apredict", return_value='{"filters": []}')
    retriever = VectorIndexAutoRetriever(
        vector_index,
        VectorStoreInfo(content_info="Documents", metadata_info=[]),
        llm=MockLLM(),
        max_top_k=2,
        similarity_top_k=6,
    )

    results = (
        await retriever.aretrieve("query") if use_async else retriever.retrieve("query")
    )

    assert len(results) == 2

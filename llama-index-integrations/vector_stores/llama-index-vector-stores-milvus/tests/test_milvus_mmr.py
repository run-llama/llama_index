from pathlib import Path
from typing import Any, List

import pytest
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores.types import (
    VectorStoreQuery,
    VectorStoreQueryMode,
)
from llama_index.vector_stores.milvus import MilvusVectorStore


def _nodes() -> List[TextNode]:
    return [
        TextNode(id_="a", text="a", embedding=[1.0, 0.0], metadata={"tag": "a"}),
        TextNode(id_="b", text="b", embedding=[0.9, 0.1], metadata={"tag": "b"}),
        TextNode(id_="c", text="c", embedding=[0.0, 1.0], metadata={"tag": "c"}),
    ]


def _store(tmp_path: Path, **kwargs: Any) -> MilvusVectorStore:
    store = MilvusVectorStore(
        uri=str(tmp_path / "milvus.db"), dim=2, overwrite=True, **kwargs
    )
    store.add(_nodes())
    return store


_MMR_QUERY = VectorStoreQuery(
    query_embedding=[1.0, 0.0], similarity_top_k=2, mode=VectorStoreQueryMode.MMR
)


@pytest.mark.parametrize(
    "store_kwargs",
    [{}, {"embedding_field": "vector"}, {"output_fields": ["tag"]}],
)
def test_mmr_query(tmp_path: Path, store_kwargs: dict) -> None:
    result = _store(tmp_path, **store_kwargs).query(_MMR_QUERY)
    assert result.ids == ["a", "b"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "store_kwargs",
    [{}, {"embedding_field": "vector"}, {"output_fields": ["tag"]}],
)
async def test_mmr_aquery(tmp_path: Path, store_kwargs: dict) -> None:
    result = await _store(tmp_path, **store_kwargs).aquery(_MMR_QUERY)
    assert result.ids == ["a", "b"]


def test_mmr_query_does_not_add_embedding_to_metadata(tmp_path: Path) -> None:
    result = _store(tmp_path, output_fields=["tag"]).query(_MMR_QUERY)
    assert [node.metadata for node in result.nodes] == [{"tag": "a"}, {"tag": "b"}]

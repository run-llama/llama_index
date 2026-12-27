from typing import List

import pytest

from llama_index.core.base.embeddings.base import SimilarityMode
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.selectors.embedding_selectors import EmbeddingSingleSelector


class ChoiceEmbedding(MockEmbedding):
    def _get_query_embedding(self, query: str) -> List[float]:
        return [1.0, 0.0]

    async def _aget_query_embedding(self, query: str) -> List[float]:
        return self._get_query_embedding(query)

    def _get_text_embedding(self, text: str) -> List[float]:
        return [1.0, 0.0] if text == "aligned" else [2.0, 2.0]

    async def _aget_text_embedding(self, text: str) -> List[float]:
        return self._get_text_embedding(text)


class DotProductEmbedding(ChoiceEmbedding):
    def similarity(
        self,
        embedding1: List[float],
        embedding2: List[float],
        mode: SimilarityMode = SimilarityMode.DOT_PRODUCT,
    ) -> float:
        return super().similarity(embedding1, embedding2, mode=mode)


@pytest.mark.parametrize(
    ("embedding_cls", "expected_index", "expected_score"),
    [(ChoiceEmbedding, 0, "1.00"), (DotProductEmbedding, 1, "2.00")],
)
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.asyncio
async def test_selector_uses_embedding_similarity(
    embedding_cls: type[ChoiceEmbedding],
    expected_index: int,
    expected_score: str,
    use_async: bool,
) -> None:
    selector = EmbeddingSingleSelector(embedding_cls(embed_dim=2))

    if use_async:
        result = await selector.aselect(["aligned", "larger"], "query")
    else:
        result = selector.select(["aligned", "larger"], "query")

    assert result.ind == expected_index
    assert result.reason == f"Top similarity match: {expected_score}, None"

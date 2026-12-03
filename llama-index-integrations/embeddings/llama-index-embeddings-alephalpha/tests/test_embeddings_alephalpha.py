import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

from aleph_alpha_client import SemanticRepresentation
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.embeddings.alephalpha import AlephAlphaEmbedding


def test_anyscale_class():
    emb = AlephAlphaEmbedding(token="fake_token", model="luminous-base")
    assert isinstance(emb, BaseEmbedding)


def test_async_embeddings_are_awaited():
    emb = AlephAlphaEmbedding(token="fake_token", model="luminous-base")
    aclient = MagicMock()
    aclient.semantic_embed = AsyncMock(return_value=MagicMock(embedding=[0.1, 0.2]))
    aclient.batch_semantic_embed = AsyncMock(
        return_value=MagicMock(embeddings=[[0.1, 0.2], [0.3, 0.4]])
    )

    async def run():
        return (
            await emb.aget_query_embedding("query"),
            await emb.aget_text_embedding("text"),
            await emb._aget_text_embeddings(["a", "b"]),
        )

    with patch.object(AlephAlphaEmbedding, "_get_aclient", return_value=aclient):
        query, text, texts = asyncio.run(run())

    assert query == [0.1, 0.2]
    assert text == [0.1, 0.2]
    assert texts == [[0.1, 0.2], [0.3, 0.4]]
    reps = [
        call.kwargs["request"].representation
        for call in aclient.semantic_embed.await_args_list
    ]
    assert reps == [SemanticRepresentation.Query, SemanticRepresentation.Document]
    batch_request = aclient.batch_semantic_embed.await_args.kwargs["request"]
    assert batch_request.representation == SemanticRepresentation.Document

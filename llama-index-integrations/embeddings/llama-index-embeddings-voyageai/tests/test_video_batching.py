from unittest.mock import AsyncMock, Mock, patch

import pytest

from llama_index.embeddings.voyageai import VoyageEmbedding
from llama_index.embeddings.voyageai.base import VIDEO_SUPPORT


@pytest.mark.skipif(not VIDEO_SUPPORT, reason="Video support requires voyageai>=0.3.6")
@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_video_batch_size_and_order(use_async):
    emb = VoyageEmbedding(
        model_name="voyage-multimodal-3.5", voyage_api_key="test", embed_batch_size=2
    )
    paths = ["first.mp4", "second.mp4", "third.mp4"]
    videos = [Mock() for _ in paths]
    responses = [Mock(embeddings=[[1.0], [2.0]]), Mock(embeddings=[[3.0]])]
    with patch(
        "llama_index.embeddings.voyageai.base.Video.from_path", side_effect=videos
    ):
        if use_async:
            send = AsyncMock(side_effect=responses)
            emb._aclient.multimodal_embed = send
            result = await emb.aget_video_embeddings(paths, input_type="document")
        else:
            send = Mock(side_effect=responses)
            emb._client.multimodal_embed = send
            result = emb.get_video_embeddings(paths, input_type="document")
    assert result == [[1.0], [2.0], [3.0]]
    assert [call.kwargs["inputs"] for call in send.call_args_list] == [
        [[videos[0]], [videos[1]]],
        [[videos[2]]],
    ]
    assert all(call.kwargs["input_type"] == "document" for call in send.call_args_list)


@pytest.mark.asyncio
async def test_empty_video_batches():
    emb = VoyageEmbedding(model_name="voyage-multimodal-3.5", voyage_api_key="test")
    with (
        patch.object(emb._client, "multimodal_embed") as sync_send,
        patch.object(emb._aclient, "multimodal_embed") as async_send,
    ):
        assert emb.get_video_embeddings([]) == []
        assert await emb.aget_video_embeddings([]) == []
        sync_send.assert_not_called()
        async_send.assert_not_called()

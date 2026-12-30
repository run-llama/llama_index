from unittest.mock import AsyncMock, Mock, patch

import pytest
from PIL import Image

from llama_index.core.llms import ImageBlock, TextBlock
from llama_index.embeddings.voyageai import VoyageEmbedding


@pytest.fixture
def model():
    return VoyageEmbedding(
        model_name="voyage-multimodal-3.5",
        voyage_api_key="test",
        embed_batch_size=2,
        truncation=False,
        output_dimension=256,
        output_dtype="float",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_interleaved_document(model, tmp_path, use_async):
    path = tmp_path / "figure.png"
    Image.new("RGB", (8, 8), "red").save(path)
    blocks = [
        TextBlock(text="Before"),
        ImageBlock(path=path),
        TextBlock(text="After"),
        ImageBlock(image=path.read_bytes()),
    ]
    method = "acreate" if use_async else "create"
    with patch(f"voyageai.MultimodalEmbedding.{method}") as send:
        send.return_value = Mock(
            data=[Mock(embedding=[0.25, 0.75])],
            usage=Mock(text_tokens=2, image_pixels=128, video_pixels=0, total_tokens=4),
        )
        if use_async:
            result = await model.aembed(blocks, input_type="document")
        else:
            result = model.embed(blocks, input_type="document")
    assert result == [0.25, 0.75]
    send.assert_called_once()
    kwargs = send.call_args.kwargs
    (document,) = kwargs["inputs"]
    content = document["content"]
    assert [block["type"] for block in content] == [
        "text",
        "image_base64",
        "text",
        "image_base64",
    ]
    assert [block["text"] for block in content[::2]] == ["Before", "After"]
    assert content[1]["image_base64"] == content[3]["image_base64"]
    assert kwargs["input_type"] == "document"
    assert kwargs["model"] == model.model_name
    assert kwargs["truncation"] is False
    assert kwargs["output_dimension"] == 256
    assert kwargs["output_dtype"] == "float"


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_batch_order(model, use_async):
    documents = [[TextBlock(text=t)] for t in ("one", "two", "three")]
    responses = [Mock(embeddings=[[1.0], [2.0]]), Mock(embeddings=[[3.0]])]
    if use_async:
        send = AsyncMock(side_effect=responses)
        model._aclient.multimodal_embed = send
        result = await model.aembed_batch(documents)
    else:
        send = Mock(side_effect=responses)
        model._client.multimodal_embed = send
        result = model.embed_batch(documents)
    assert result == [[1.0], [2.0], [3.0]]
    assert [call.kwargs["inputs"] for call in send.call_args_list] == [
        [["one"], ["two"]],
        [["three"]],
    ]


def test_invalid_inputs_do_not_call_voyage(model):
    with patch.object(model._client, "multimodal_embed") as send:
        assert model.embed_batch([]) == []
        with pytest.raises(ValueError, match="at least one"):
            model.embed([])
        with pytest.raises(TypeError, match="TextBlock or ImageBlock"):
            model.embed(["untyped"])
        with pytest.raises(ValueError, match="local path"):
            model.embed([ImageBlock(url="https://example.com/test.png")])
        model.model_name = "voyage-3"
        with pytest.raises(ValueError, match="not a multimodal model"):
            model.embed([TextBlock(text="example")])
        send.assert_not_called()

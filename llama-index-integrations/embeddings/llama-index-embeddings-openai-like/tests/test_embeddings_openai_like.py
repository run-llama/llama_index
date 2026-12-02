import json

import httpx
import pytest
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.embeddings.openai_like import OpenAILikeEmbedding


def test_openai_embedding_class():
    names_of_base_classes = [b.__name__ for b in OpenAILikeEmbedding.__mro__]
    assert BaseEmbedding.__name__ in names_of_base_classes


def test_init():
    embed_model = OpenAILikeEmbedding(
        model_name="model-name",
        api_key="fake",
        api_base="http://localhost:1234/v1",
        embed_batch_size=1,
    )
    assert embed_model.model_name == "model-name"
    assert embed_model.api_key == "fake"
    assert embed_model.api_base == "http://localhost:1234/v1"
    assert embed_model.embed_batch_size == 1

    with pytest.raises(TypeError):
        embed_model = OpenAILikeEmbedding(
            model="model-name",
        )


def test_get_text_embedding_uses_custom_model_and_endpoint():
    def handle_request(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url == httpx.URL("https://embeddings.example.com/v1/embeddings")
        body = json.loads(request.content)
        assert body["model"] == "custom-embedding-model"
        assert body["input"] == ["hello"]
        return httpx.Response(
            200,
            json={"data": [{"embedding": [0.25, 0.75], "index": 0}]},
        )

    with httpx.Client(transport=httpx.MockTransport(handle_request)) as client:
        embed_model = OpenAILikeEmbedding(
            model_name="custom-embedding-model",
            api_base="https://embeddings.example.com/v1",
            http_client=client,
            max_retries=0,
        )
        assert embed_model.get_text_embedding("hello") == [0.25, 0.75]

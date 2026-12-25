import json
from io import BytesIO
from typing import Any
from unittest.mock import patch

import pytest

from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.embeddings.sagemaker_endpoint import SageMakerEmbedding
from llama_index.embeddings.sagemaker_endpoint.utils import IOHandler


def test_text_inference_embedding_class():
    names_of_base_classes = [b.__name__ for b in SageMakerEmbedding.__mro__]
    assert BaseEmbedding.__name__ in names_of_base_classes


def _embedding_model(response: list, **kwargs: Any) -> SageMakerEmbedding:
    with patch(
        "llama_index.embeddings.sagemaker_endpoint.base.get_aws_service_client"
    ) as get_client:
        get_client.return_value.invoke_endpoint.return_value = {
            "Body": BytesIO(json.dumps(response).encode())
        }
        return SageMakerEmbedding(endpoint_name="test", **kwargs)


@pytest.mark.parametrize("response", [[[0.1, 0.2]], [[[0.1, 0.2]]]])
def test_single_embedding(response: list) -> None:
    assert _embedding_model(response).get_text_embedding("text") == [0.1, 0.2]
    assert _embedding_model(response).get_query_embedding("query") == [0.1, 0.2]


def test_batch_preserves_one_vector_per_text() -> None:
    model = _embedding_model([[[0.1, 0.2]], [[0.3, 0.4]]])
    assert model.get_text_embedding_batch(["first", "second"]) == [
        [0.1, 0.2],
        [0.3, 0.4],
    ]


TOKEN_VECTORS = [[0.1, 0.2], [0.3, 0.4]]


@pytest.mark.parametrize("row", [[[]], TOKEN_VECTORS, [TOKEN_VECTORS]])
def test_rejects_nested_rows_without_a_single_vector(row: list) -> None:
    model = _embedding_model([row])
    with pytest.raises(ValueError, match="content_handler"):
        model.get_text_embedding("text")


def test_custom_handler_can_pool_token_embeddings() -> None:
    class FirstTokenHandler(IOHandler):
        def deserialize_output(self, response: Any) -> list[list[float]]:
            return [tokens[0] for tokens in super().deserialize_output(response)]

    model = _embedding_model([TOKEN_VECTORS], content_handler=FirstTokenHandler())
    assert model.get_text_embedding("two tokens") == [0.1, 0.2]

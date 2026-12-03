import pytest

from llama_index.core.embeddings import loading
from llama_index.core.embeddings.mock_embed_model import MockEmbedding


def test_load_embed_model_invalid_name_lists_available_embeddings(monkeypatch):
    monkeypatch.setattr(
        loading,
        "RECOGNIZED_EMBEDDINGS",
        {"Zebra": MockEmbedding, "Alpha": MockEmbedding},
    )

    with pytest.raises(ValueError) as exc_info:
        loading.load_embed_model({"class_name": "UnknownEmbedding"})

    assert str(exc_info.value) == (
        "Invalid Embedding name: UnknownEmbedding. Available embeddings: Alpha, Zebra"
    )

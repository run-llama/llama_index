from unittest.mock import MagicMock, patch

from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.embeddings.huggingface import (
    HuggingFaceEmbedding,
    HuggingFaceInferenceAPIEmbedding,
)


def test_huggingfaceembedding_class():
    names_of_base_classes = [b.__name__ for b in HuggingFaceEmbedding.__mro__]
    assert BaseEmbedding.__name__ in names_of_base_classes


def test_huggingfaceapiembedding_class():
    names_of_base_classes = [
        b.__name__ for b in HuggingFaceInferenceAPIEmbedding.__mro__
    ]
    assert BaseEmbedding.__name__ in names_of_base_classes


def test_embedding_retry():
    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en")

    # Test successful embedding
    result = embed_model._embed(["This is a test sentence"])
    assert isinstance(result, list)
    assert len(result) == 1
    assert isinstance(result[0], list)
    assert all(isinstance(x, float) for x in result[0])


def test_huggingfaceembedding_revision_is_stored_and_forwarded():
    """Revision must be part of to_dict() so ingestion cache keys differ per revision."""
    fake_model = MagicMock()
    fake_model.max_seq_length = 512
    with patch(
        "llama_index.embeddings.huggingface.base.SentenceTransformer",
        return_value=fake_model,
    ) as mock_st:
        old = HuggingFaceEmbedding(model_name="some/model", revision="rev-old")
        new = HuggingFaceEmbedding(model_name="some/model", revision="rev-new")
        unpinned = HuggingFaceEmbedding(model_name="some/model")

    assert [call.kwargs["revision"] for call in mock_st.call_args_list] == [
        "rev-old",
        "rev-new",
        None,
    ]
    assert old.to_dict()["revision"] == "rev-old"
    assert new.to_dict()["revision"] == "rev-new"
    assert old.to_dict() != new.to_dict()
    # An unset revision must stay out of to_dict(), so ingestion cache keys
    # for unpinned models are unchanged from before the field existed.
    assert "revision" not in unpinned.to_dict()

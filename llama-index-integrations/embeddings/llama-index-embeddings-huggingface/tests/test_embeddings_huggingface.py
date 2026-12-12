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


def test_revision_is_stored_and_changes_ingestion_cache_key():
    from unittest.mock import MagicMock, patch

    from llama_index.core.ingestion.pipeline import get_transformation_hash
    from llama_index.core.schema import TextNode

    def make(**kwargs):
        with patch(
            "llama_index.embeddings.huggingface.base.SentenceTransformer"
        ) as loader:
            loader.return_value = MagicMock(max_seq_length=256)
            embed_model = HuggingFaceEmbedding(
                model_name="org/embedder", device="cpu", **kwargs
            )
        return embed_model, loader

    rev_a, loader = make(revision="rev-a")
    rev_b, _ = make(revision="rev-b")
    unpinned, _ = make()

    assert loader.call_args.kwargs["revision"] == "rev-a"
    assert rev_a.to_dict()["revision"] == "rev-a"
    assert unpinned.to_dict()["revision"] is None

    # Two revisions of one model ID embed differently, so the ingestion cache
    # must not return one revision's embeddings to the other.
    nodes = [TextNode(text="refund policy")]
    assert get_transformation_hash(nodes, rev_a) != get_transformation_hash(
        nodes, rev_b
    )

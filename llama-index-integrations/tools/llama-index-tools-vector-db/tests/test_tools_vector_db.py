from unittest.mock import MagicMock

from llama_index.core import VectorStoreIndex
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.schema import TextNode
from llama_index.core.tools.tool_spec.base import BaseToolSpec
from llama_index.tools.vector_db import VectorDBToolSpec


def test_class():
    names_of_base_classes = [b.__name__ for b in VectorDBToolSpec.__mro__]
    assert BaseToolSpec.__name__ in names_of_base_classes


def test_auto_retrieve_fn_uses_top_k(monkeypatch):
    index = VectorStoreIndex(
        nodes=[TextNode(text=f"node {i}") for i in range(6)],
        embed_model=MockEmbedding(embed_dim=4),
    )
    retrievers = []

    def fake_from_args(retriever, **kwargs):
        retrievers.append(retriever)
        engine = MagicMock()
        engine.query.return_value = "response"
        return engine

    monkeypatch.setattr(RetrieverQueryEngine, "from_args", fake_from_args)

    result = VectorDBToolSpec(index=index).auto_retrieve_fn(
        query="node", top_k=5, filter_key_list=[], filter_value_list=[]
    )

    assert result == "response"
    assert len(retrievers[0].retrieve("node")) == 5

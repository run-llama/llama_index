import asyncio
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

import pytest
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.embeddings.openai_like import OpenAILikeEmbedding

QWEN3_QUERY_INSTRUCTION = (
    "Instruct: Given a web search query, retrieve relevant passages that answer "
    "the query\nQuery: "
)


def _make_embed(**kwargs: Any) -> OpenAILikeEmbedding:
    params: Dict[str, Any] = {
        "model_name": "model-name",
        "api_key": "fake",
        "api_base": "http://localhost:1234/v1",
        "embed_batch_size": 10,
    }
    params.update(kwargs)
    return OpenAILikeEmbedding(**params)


class _FakeEmbeddings:
    def __init__(self, captured: Dict[str, Any]) -> None:
        self._captured = captured

    def create(self, input: List[str], model: str, **kwargs: Any) -> MagicMock:
        self._captured["input"] = list(input)
        self._captured["model"] = model
        self._captured["kwargs"] = kwargs
        data = [MagicMock(embedding=[0.1, 0.2, float(i)]) for i, _ in enumerate(input)]
        return MagicMock(data=data)


class _FakeAsyncEmbeddings:
    def __init__(self, captured: Dict[str, Any]) -> None:
        self._captured = captured

    async def create(self, input: List[str], model: str, **kwargs: Any) -> MagicMock:
        self._captured["input"] = list(input)
        self._captured["model"] = model
        self._captured["kwargs"] = kwargs
        data = [MagicMock(embedding=[0.1, 0.2, float(i)]) for i, _ in enumerate(input)]
        return MagicMock(data=data)


class _FakeClient:
    def __init__(self, captured: Dict[str, Any]) -> None:
        self.embeddings = _FakeEmbeddings(captured)


class _FakeAsyncClient:
    def __init__(self, captured: Dict[str, Any]) -> None:
        self.embeddings = _FakeAsyncEmbeddings(captured)


def _patch_clients(embed: OpenAILikeEmbedding, captured: Dict[str, Any]):
    return (
        patch.object(embed, "_get_client", return_value=_FakeClient(captured)),
        patch.object(embed, "_get_aclient", return_value=_FakeAsyncClient(captured)),
    )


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


def test_instruction_fields_default_none():
    embed_model = _make_embed()
    assert embed_model.query_instruction is None
    assert embed_model.text_instruction is None


def test_instruction_fields_set_correctly():
    embed_model = _make_embed(
        query_instruction="Query instruction:",
        text_instruction="Text instruction:",
    )
    assert embed_model.query_instruction == "Query instruction:"
    assert embed_model.text_instruction == "Text instruction:"


def test_default_query_embedding_replaces_newlines():
    embed_model = _make_embed()
    captured: Dict[str, Any] = {}
    client_patch, aclient_patch = _patch_clients(embed_model, captured)
    with client_patch, aclient_patch:
        embedding = embed_model._get_query_embedding("hello\nworld")
    assert captured["input"] == ["hello world"]
    assert embedding == [0.1, 0.2, 0.0]


def test_default_text_embedding_replaces_newlines():
    embed_model = _make_embed()
    captured: Dict[str, Any] = {}
    client_patch, aclient_patch = _patch_clients(embed_model, captured)
    with client_patch, aclient_patch:
        embed_model._get_text_embedding("doc\ntext")
        assert captured["input"] == ["doc text"]
        embed_model._get_text_embeddings(["a\nb", "c"])
        assert captured["input"] == ["a b", "c"]


def test_query_embedding_prepends_instruction_as_given():
    embed_model = _make_embed(query_instruction="search_query: ")
    captured: Dict[str, Any] = {}
    client_patch, aclient_patch = _patch_clients(embed_model, captured)
    with client_patch, aclient_patch:
        embed_model._get_query_embedding("What is AI?")
    assert captured["input"] == ["search_query: What is AI?"]


def test_query_instruction_does_not_apply_to_text():
    embed_model = _make_embed(query_instruction="search_query: ")
    captured: Dict[str, Any] = {}
    client_patch, aclient_patch = _patch_clients(embed_model, captured)
    with client_patch, aclient_patch:
        embed_model._get_text_embedding("Paris is the capital of France.")
    assert captured["input"] == ["Paris is the capital of France."]


def test_text_embedding_prepends_instruction_as_given():
    embed_model = _make_embed(text_instruction="search_document: ")
    captured: Dict[str, Any] = {}
    client_patch, aclient_patch = _patch_clients(embed_model, captured)
    with client_patch, aclient_patch:
        embed_model._get_text_embedding("AI is a field of computer science")
    assert captured["input"] == ["search_document: AI is a field of computer science"]


def test_batch_text_embeddings_prepend_instruction():
    embed_model = _make_embed(text_instruction="passage: ")
    captured: Dict[str, Any] = {}
    client_patch, aclient_patch = _patch_clients(embed_model, captured)
    with client_patch, aclient_patch:
        embeddings = embed_model._get_text_embeddings(["Text 1", "Text 2"])
    assert captured["input"] == ["passage: Text 1", "passage: Text 2"]
    assert embeddings == [[0.1, 0.2, 0.0], [0.1, 0.2, 1.0]]


def test_multiline_query_instruction_is_preserved():
    embed_model = _make_embed(query_instruction=QWEN3_QUERY_INSTRUCTION)
    captured: Dict[str, Any] = {}
    client_patch, aclient_patch = _patch_clients(embed_model, captured)
    with client_patch, aclient_patch:
        embed_model._get_query_embedding("What is the capital of France?")
    expected = QWEN3_QUERY_INSTRUCTION + "What is the capital of France?"
    assert captured["input"] == [expected]
    assert "\n" in captured["input"][0]


def test_async_query_embedding_prepends_instruction():
    embed_model = _make_embed(query_instruction=QWEN3_QUERY_INSTRUCTION)
    captured: Dict[str, Any] = {}
    client_patch, aclient_patch = _patch_clients(embed_model, captured)
    with client_patch, aclient_patch:
        asyncio.run(embed_model._aget_query_embedding("What is AI?"))
    assert captured["input"] == [QWEN3_QUERY_INSTRUCTION + "What is AI?"]


def test_async_text_embedding_prepends_instruction():
    embed_model = _make_embed(text_instruction="search_document: ")
    captured: Dict[str, Any] = {}
    client_patch, aclient_patch = _patch_clients(embed_model, captured)
    with client_patch, aclient_patch:
        asyncio.run(embed_model._aget_text_embedding("AI is computer science"))
    assert captured["input"] == ["search_document: AI is computer science"]


def test_async_batch_text_embeddings_prepend_instruction():
    embed_model = _make_embed(text_instruction="passage: ")
    captured: Dict[str, Any] = {}
    client_patch, aclient_patch = _patch_clients(embed_model, captured)
    with client_patch, aclient_patch:
        asyncio.run(embed_model._aget_text_embeddings(["Text 1", "Text 2"]))
    assert captured["input"] == ["passage: Text 1", "passage: Text 2"]


def test_async_default_query_embedding_replaces_newlines():
    embed_model = _make_embed()
    captured: Dict[str, Any] = {}
    client_patch, aclient_patch = _patch_clients(embed_model, captured)
    with client_patch, aclient_patch:
        asyncio.run(embed_model._aget_query_embedding("hello\nworld"))
    assert captured["input"] == ["hello world"]


def test_public_query_and_text_methods_use_instructions():
    embed_model = _make_embed(
        query_instruction="query: ",
        text_instruction="passage: ",
    )
    captured: Dict[str, Any] = {}
    client_patch, aclient_patch = _patch_clients(embed_model, captured)
    with client_patch, aclient_patch:
        embed_model.get_query_embedding("What is AI?")
        assert captured["input"] == ["query: What is AI?"]
        embed_model.get_text_embedding("AI is computer science")
        assert captured["input"] == ["passage: AI is computer science"]
        embed_model.get_text_embedding_batch(["Doc 1", "Doc 2"])
        assert captured["input"] == ["passage: Doc 1", "passage: Doc 2"]


def test_instruction_is_not_stripped_or_spaced():
    embed_model = _make_embed(query_instruction="  Query:")
    captured: Dict[str, Any] = {}
    client_patch, aclient_patch = _patch_clients(embed_model, captured)
    with client_patch, aclient_patch:
        embed_model._get_query_embedding("What is AI?")
    assert captured["input"] == ["  Query:What is AI?"]


def test_empty_instruction_keeps_default_newline_replacement():
    embed_model = _make_embed(query_instruction="", text_instruction="")
    captured: Dict[str, Any] = {}
    client_patch, aclient_patch = _patch_clients(embed_model, captured)
    with client_patch, aclient_patch:
        embed_model._get_query_embedding("hello\nworld")
    assert captured["input"] == ["hello world"]
    with client_patch, aclient_patch:
        embed_model._get_text_embedding("doc\ntext")
    assert captured["input"] == ["doc text"]


def test_optional_instruction_type_accepts_none():
    query_instruction: Optional[str] = None
    text_instruction: Optional[str] = None
    embed_model = _make_embed(
        query_instruction=query_instruction,
        text_instruction=text_instruction,
    )
    assert embed_model.query_instruction is None
    assert embed_model.text_instruction is None

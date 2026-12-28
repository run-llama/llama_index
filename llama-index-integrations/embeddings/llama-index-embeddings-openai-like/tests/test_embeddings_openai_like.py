import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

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


def _make_mock_client(create):
    return SimpleNamespace(embeddings=SimpleNamespace(create=create))


def _make_embedding(monkeypatch, *, query_instruction=None, text_instruction=None):
    embed_model = OpenAILikeEmbedding(
        model_name="model-name",
        query_instruction=query_instruction,
        text_instruction=text_instruction,
    )
    sync_create = Mock(
        return_value=SimpleNamespace(
            data=[SimpleNamespace(embedding=[0.1]) for _ in range(3)]
        )
    )
    async_create = AsyncMock(
        return_value=SimpleNamespace(
            data=[SimpleNamespace(embedding=[0.1]) for _ in range(3)]
        )
    )
    monkeypatch.setattr(
        embed_model, "_get_client", lambda: _make_mock_client(sync_create)
    )
    monkeypatch.setattr(
        embed_model, "_get_aclient", lambda: _make_mock_client(async_create)
    )
    return embed_model, sync_create, async_create


def test_query_instruction_is_prepended_and_preserves_newlines(monkeypatch):
    query_instruction = "task: search\nquery: "
    embed_model, sync_create, _ = _make_embedding(
        monkeypatch, query_instruction=query_instruction
    )

    embed_model._get_query_embedding("Find\nthis")

    assert sync_create.call_args.kwargs["input"] == ["task: search\nquery: Find this"]


def test_text_instruction_is_prepended_and_preserves_newlines(monkeypatch):
    text_instruction = "title: passage\nbody: "
    embed_model, sync_create, _ = _make_embedding(
        monkeypatch, text_instruction=text_instruction
    )

    embed_model._get_text_embedding("A\ndocument")

    assert sync_create.call_args.kwargs["input"] == ["title: passage\nbody: A document"]


def test_text_instruction_is_applied_to_each_sync_batch_input(monkeypatch):
    text_instruction = "title: passage\nbody: "
    embed_model, sync_create, _ = _make_embedding(
        monkeypatch, text_instruction=text_instruction
    )

    embed_model._get_text_embeddings(["First\npart", "Second"])

    assert sync_create.call_args.kwargs["input"] == [
        "title: passage\nbody: First part",
        "title: passage\nbody: Second",
    ]


def test_async_query_instruction_is_prepended_and_preserves_newlines(monkeypatch):
    query_instruction = "task: search\nquery: "
    embed_model, _, async_create = _make_embedding(
        monkeypatch, query_instruction=query_instruction
    )

    asyncio.run(embed_model._aget_query_embedding("Find\nthis"))

    assert async_create.call_args.kwargs["input"] == ["task: search\nquery: Find this"]


def test_async_text_instruction_is_applied_to_each_batch_input(monkeypatch):
    text_instruction = "title: passage\nbody: "
    embed_model, _, async_create = _make_embedding(
        monkeypatch, text_instruction=text_instruction
    )

    asyncio.run(embed_model._aget_text_embedding("A\ndocument"))
    asyncio.run(embed_model._aget_text_embeddings(["First\npart", "Second"]))

    assert [call.kwargs["input"] for call in async_create.call_args_list] == [
        ["title: passage\nbody: A document"],
        ["title: passage\nbody: First part", "title: passage\nbody: Second"],
    ]


def test_omitted_instructions_preserve_existing_sync_and_async_behavior(monkeypatch):
    embed_model, sync_create, async_create = _make_embedding(monkeypatch)

    embed_model._get_query_embedding("Question\ncontinued")
    embed_model._get_text_embedding("Document\ncontinued")
    embed_model._get_text_embeddings(["First\ncontinued", "Second"])
    asyncio.run(embed_model._aget_query_embedding("Async question\ncontinued"))
    asyncio.run(embed_model._aget_text_embedding("Async document\ncontinued"))
    asyncio.run(embed_model._aget_text_embeddings(["Async batch\ncontinued"]))

    assert [call.kwargs["input"] for call in sync_create.call_args_list] == [
        ["Question continued"],
        ["Document continued"],
        ["First continued", "Second"],
    ]
    assert [call.kwargs["input"] for call in async_create.call_args_list] == [
        ["Async question continued"],
        ["Async document continued"],
        ["Async batch continued"],
    ]


def test_public_sync_methods_forward_instructions_and_preserve_batch_order(
    monkeypatch,
):
    embed_model = OpenAILikeEmbedding(
        model_name="mock-model",
        api_key="fake-key",
        api_base="http://localhost:1234/v1",
        additional_kwargs={"user": "embedding-test"},
        query_instruction="query: ",
        text_instruction="document: ",
    )
    embeddings_by_input = {
        "query: question": [0.1],
        "document: document": [0.2],
        "document: first": [0.3],
        "document: second": [0.4],
    }

    def create(*, input, model, user):
        assert model == "mock-model"
        assert user == "embedding-test"
        return SimpleNamespace(
            data=[
                SimpleNamespace(embedding=embeddings_by_input[item]) for item in input
            ]
        )

    create_mock = Mock(side_effect=create)
    client = _make_mock_client(create_mock)
    monkeypatch.setattr(embed_model, "_get_client", lambda: client)

    assert embed_model.get_query_embedding("question") == [0.1]
    assert embed_model.get_text_embedding("document") == [0.2]
    assert embed_model.get_text_embedding_batch(["first", "second"]) == [
        [0.3],
        [0.4],
    ]
    assert create_mock.call_args_list == [
        call(input=["query: question"], model="mock-model", user="embedding-test"),
        call(
            input=["document: document"],
            model="mock-model",
            user="embedding-test",
        ),
        call(
            input=["document: first", "document: second"],
            model="mock-model",
            user="embedding-test",
        ),
    ]

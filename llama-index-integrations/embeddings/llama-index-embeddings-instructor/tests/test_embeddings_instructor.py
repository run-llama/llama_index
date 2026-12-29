from typing import Any, List, Optional

import numpy as np
import pytest
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.embeddings.instructor import InstructorEmbedding
from llama_index.embeddings.instructor import base as instructor_base
from llama_index.embeddings.instructor.utils import (
    DEFAULT_EMBED_INSTRUCTION,
    DEFAULT_QUERY_INSTRUCTION,
)


class FakeTokenizer:
    def __call__(self, text: str) -> dict:
        # one id per whitespace-separated word, plus a trailing EOS
        return {"input_ids": [0] * len(text.split()) + [1]}


class FakeSentenceTransformer:
    def __init__(self, model_name: str, **kwargs: Any) -> None:
        self.model_name = model_name
        self.kwargs = kwargs
        self.include_prompt: Optional[bool] = None
        self.tokenizer = FakeTokenizer()
        self.calls: List[dict] = []

    def set_pooling_include_prompt(self, include_prompt: bool) -> None:
        self.include_prompt = include_prompt

    def encode(self, sentences: List[str], prompt: Optional[str] = None) -> Any:
        self.calls.append({"sentences": sentences, "prompt": prompt})
        return np.array([[float(len(s)), float(len(prompt or ""))] for s in sentences])


@pytest.fixture
def fake_st(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(instructor_base, "SentenceTransformer", FakeSentenceTransformer)


def test_instructor_embedding_class() -> None:
    names_of_base_classes = [b.__name__ for b in InstructorEmbedding.__mro__]
    assert BaseEmbedding.__name__ in names_of_base_classes


def test_model_loading_excludes_instruction_from_pooling(fake_st: None) -> None:
    embed = InstructorEmbedding(cache_folder="hf-cache", device="cpu")
    assert embed._model.model_name == "hkunlp/instructor-base"
    assert embed._model.kwargs == {"cache_folder": "hf-cache", "device": "cpu"}
    assert embed._model.include_prompt is False


def test_default_instructions_are_passed_as_prompts(fake_st: None) -> None:
    embed = InstructorEmbedding()
    assert embed.get_query_embedding(" query ") == [
        5.0,
        float(len(DEFAULT_QUERY_INSTRUCTION)),
    ]
    assert embed._model.calls[-1] == {
        "sentences": ["query"],
        "prompt": DEFAULT_QUERY_INSTRUCTION,
    }

    assert embed.get_text_embedding_batch(["a", "bb"]) == [
        [1.0, float(len(DEFAULT_EMBED_INSTRUCTION))],
        [2.0, float(len(DEFAULT_EMBED_INSTRUCTION))],
    ]
    assert embed._model.calls[-1] == {
        "sentences": ["a", "bb"],
        "prompt": DEFAULT_EMBED_INSTRUCTION,
    }


def test_mixed_instructions_keep_input_order(fake_st: None) -> None:
    embed = InstructorEmbedding()
    result = embed._embed(
        [["first one: ", "aaa"], ["second one: ", "b"], ["first one: ", "cc"]]
    )
    assert result == [[3.0, 11.0], [1.0, 12.0], [2.0, 11.0]]
    assert embed._model.calls == [
        {"sentences": ["aaa", "cc"], "prompt": "first one: "},
        {"sentences": ["b"], "prompt": "second one: "},
    ]


def test_custom_and_short_instructions(fake_st: None) -> None:
    embed = InstructorEmbedding(
        query_instruction="Represent the question: ", text_instruction="doc:"
    )
    embed.get_query_embedding("q")
    assert embed._model.calls[-1] == {
        "sentences": ["q"],
        "prompt": "Represent the question: ",
    }

    # InstructorEmbedding pooled instructions of at most one token together
    # with the text, so they are prepended instead of masked
    embed.get_text_embedding("t")
    assert embed._model.calls[-1] == {"sentences": ["doc:t"], "prompt": None}


def test_no_instruction_for_unknown_models(fake_st: None) -> None:
    embed = InstructorEmbedding(model_name="some/other-model")
    embed.get_query_embedding("q")
    assert embed._model.calls[-1] == {"sentences": ["q"], "prompt": None}

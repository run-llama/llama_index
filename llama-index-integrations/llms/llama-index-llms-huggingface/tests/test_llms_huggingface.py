from unittest import mock

import pytest

from llama_index.core.base.llms.base import BaseLLM
from llama_index.llms.huggingface import HuggingFaceLLM
from llama_index.llms.huggingface import base as huggingface_base


@pytest.fixture()
def mock_from_pretrained(monkeypatch: pytest.MonkeyPatch):
    """Replace the model/tokenizer loaders so nothing is downloaded."""
    fake_model = mock.MagicMock()
    fake_model.config.to_dict.return_value = {}
    fake_model.name_or_path = "some/model"

    fake_tokenizer = mock.MagicMock()
    fake_tokenizer.name_or_path = "some/model"

    model_loader = mock.MagicMock(return_value=fake_model)
    tokenizer_loader = mock.MagicMock(return_value=fake_tokenizer)
    monkeypatch.setattr(
        huggingface_base.AutoModelForCausalLM, "from_pretrained", model_loader
    )
    monkeypatch.setattr(
        huggingface_base.AutoTokenizer, "from_pretrained", tokenizer_loader
    )
    return model_loader, tokenizer_loader


def test_embedding_class():
    names_of_base_classes = [b.__name__ for b in HuggingFaceLLM.__mro__]
    assert BaseLLM.__name__ in names_of_base_classes


def test_huggingface_llm_forwards_revision(mock_from_pretrained):
    model_loader, tokenizer_loader = mock_from_pretrained

    HuggingFaceLLM(
        model_name="some/model",
        tokenizer_name="some/model",
        revision="abc123",
    )

    assert model_loader.call_args.kwargs["revision"] == "abc123"
    assert tokenizer_loader.call_args.kwargs["revision"] == "abc123"


def test_huggingface_llm_keeps_revision_from_kwargs(mock_from_pretrained):
    model_loader, tokenizer_loader = mock_from_pretrained

    HuggingFaceLLM(
        model_name="some/model",
        tokenizer_name="some/model",
        model_kwargs={"revision": "model-kwargs-revision"},
        tokenizer_kwargs={"revision": "tokenizer-kwargs-revision"},
    )

    assert model_loader.call_args.kwargs["revision"] == "model-kwargs-revision"
    assert tokenizer_loader.call_args.kwargs["revision"] == "tokenizer-kwargs-revision"


def test_revision_is_not_forced_on_tokenizer_from_another_repo(mock_from_pretrained):
    """A model commit hash does not have to exist in the tokenizer repo."""
    model_loader, tokenizer_loader = mock_from_pretrained

    HuggingFaceLLM(
        model_name="some/model",
        tokenizer_name="other/tokenizer",
        revision="model-commit",
    )

    assert model_loader.call_args.kwargs["revision"] == "model-commit"
    assert "revision" not in tokenizer_loader.call_args.kwargs


def test_tokenizer_revision_pins_the_tokenizer_repo(mock_from_pretrained):
    model_loader, tokenizer_loader = mock_from_pretrained

    HuggingFaceLLM(
        model_name="some/model",
        tokenizer_name="other/tokenizer",
        revision="model-commit",
        tokenizer_revision="tokenizer-commit",
    )

    assert model_loader.call_args.kwargs["revision"] == "model-commit"
    assert tokenizer_loader.call_args.kwargs["revision"] == "tokenizer-commit"


def test_caller_kwargs_are_not_mutated(mock_from_pretrained):
    model_kwargs = {"trust_remote_code": True}
    tokenizer_kwargs = {"use_fast": True}

    HuggingFaceLLM(
        model_name="some/model",
        tokenizer_name="some/model",
        revision="abc123",
        model_kwargs=model_kwargs,
        tokenizer_kwargs=tokenizer_kwargs,
    )

    # the injected revisions (and `max_length`) must not leak into the caller's
    # dicts, which may be reused for another instance
    assert model_kwargs == {"trust_remote_code": True}
    assert tokenizer_kwargs == {"use_fast": True}

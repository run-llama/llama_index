"""The default OpenAI model used by SimpleMultiModalQueryEngine."""

from unittest.mock import MagicMock

import pytest

from llama_index.core.query_engine import SimpleMultiModalQueryEngine


def test_default_multi_modal_llm_is_not_a_retired_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The OpenAI fallback must not be a model OpenAI is retiring (gpt-4.1)."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    with pytest.warns(DeprecationWarning):
        engine = SimpleMultiModalQueryEngine(retriever=MagicMock())
    assert engine._multi_modal_llm.model == "gpt-6-luna"

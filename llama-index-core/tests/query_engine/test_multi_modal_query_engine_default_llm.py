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


def test_default_multi_modal_llm_uses_low_reasoning_effort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    gpt-6-luna is a reasoning model and reasoning tokens count against
    max_output_tokens, so the capped default asks for low reasoning effort.
    """
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    with pytest.warns(DeprecationWarning):
        engine = SimpleMultiModalQueryEngine(retriever=MagicMock())
    llm = engine._multi_modal_llm
    assert llm.max_output_tokens == 1000
    assert llm.reasoning_options == {"effort": "low"}
    kwargs = llm._get_model_kwargs()
    assert kwargs["reasoning"] == {"effort": "low"}
    assert kwargs["max_output_tokens"] == 1000

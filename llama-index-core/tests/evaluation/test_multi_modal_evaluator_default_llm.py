"""The default OpenAI model used by the multi-modal evaluators."""

import pytest

from llama_index.core.evaluation.multi_modal import (
    MultiModalFaithfulnessEvaluator,
    MultiModalRelevancyEvaluator,
)


@pytest.mark.parametrize(
    "evaluator_cls", [MultiModalFaithfulnessEvaluator, MultiModalRelevancyEvaluator]
)
def test_default_multi_modal_llm_is_not_a_retired_model(
    evaluator_cls: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The OpenAI fallback must not be a model OpenAI is retiring (gpt-4.1)."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    evaluator = evaluator_cls()
    assert evaluator._multi_modal_llm.model == "gpt-6-luna"


@pytest.mark.parametrize(
    "evaluator_cls", [MultiModalFaithfulnessEvaluator, MultiModalRelevancyEvaluator]
)
def test_default_multi_modal_llm_uses_low_reasoning_effort(
    evaluator_cls: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    gpt-6-luna is a reasoning model and reasoning tokens count against
    max_output_tokens, so the capped default asks for low reasoning effort.
    """
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    llm = evaluator_cls()._multi_modal_llm
    assert llm.max_output_tokens == 1000
    assert llm.reasoning_options == {"effort": "low"}
    kwargs = llm._get_model_kwargs()
    assert kwargs["reasoning"] == {"effort": "low"}
    assert kwargs["max_output_tokens"] == 1000

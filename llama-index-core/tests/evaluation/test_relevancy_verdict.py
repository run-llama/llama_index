"""Tests for RelevancyEvaluator verdict parsing."""

import asyncio
import logging
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

from llama_index.core import Settings
from llama_index.core.base.llms.types import LLMMetadata
from llama_index.core.evaluation import RelevancyEvaluator
from llama_index.core.evaluation import relevancy as relevancy_module
from llama_index.core.evaluation.base import EvaluationResult
from llama_index.core.llms.mock import MockLLM
from llama_index.core.node_parser import TokenTextSplitter

from tests.mock_utils.mock_utils import mock_tokenizer

QUERY = "What was the revenue?"
RESPONSE = "The revenue was 100."
CONTEXTS = ["The revenue was 10."]


@pytest.fixture()
def judge_llm_factory(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("llama_index.core.global_tokenizer", mock_tokenizer)
    monkeypatch.setattr(
        Settings, "_transformations", [TokenTextSplitter(tokenizer=mock_tokenizer)]
    )
    monkeypatch.setattr(Settings, "_prompt_helper", None)
    monkeypatch.setattr(Settings, "_chat_prompt_helper", None)
    monkeypatch.setattr(Settings, "_callback_manager", None)

    def make_judge_llm(judge_response: str) -> MockLLM:
        monkeypatch.setattr(MockLLM, "predict", Mock(return_value=judge_response))
        monkeypatch.setattr(MockLLM, "apredict", AsyncMock(return_value=judge_response))
        return MockLLM()

    return make_judge_llm


def _evaluate(evaluator: RelevancyEvaluator, use_async: bool) -> EvaluationResult:
    kwargs: dict[str, Any] = {
        "query": QUERY,
        "response": RESPONSE,
        "contexts": CONTEXTS,
    }
    if use_async:
        return asyncio.run(evaluator.aevaluate(**kwargs))
    return evaluator.evaluate(**kwargs)


@pytest.mark.parametrize(
    ("judge_response", "expected"),
    [
        pytest.param("YES", True, id="yes"),
        pytest.param("yes", True, id="yes-lowercase"),
        pytest.param("  YeS\t\n", True, id="yes-case-and-whitespace"),
        pytest.param("YES.", True, id="yes-period"),
        pytest.param("YES!", True, id="yes-exclamation"),
        pytest.param("**YES**", True, id="yes-markdown"),
        pytest.param("**YES.**", True, id="yes-markdown-period"),
        pytest.param("Answer: YES", True, id="answer-label"),
        pytest.param("Verdict: YES", True, id="verdict-label"),
        pytest.param("Final answer: YES.", True, id="final-answer-label"),
        pytest.param("**Verdict:** YES", True, id="bold-verdict-label"),
        pytest.param("Answer: **YES**", True, id="markdown-after-label"),
        pytest.param("**Answer**: YES", True, id="markdown-before-colon"),
        pytest.param("The answer is YES.", True, id="answer-is"),
        pytest.param("Answer - YES", True, id="answer-dash"),
        pytest.param(
            "YES, because the context supports the response.",
            True,
            id="yes-with-explanation",
        ),
        pytest.param(
            "YES. The context supports the response.",
            True,
            id="yes-sentence-then-explanation",
        ),
        pytest.param(
            "YES\n\nThe context supports the response.",
            True,
            id="yes-newline-then-explanation",
        ),
        pytest.param("> YES", True, id="blockquote"),
        pytest.param("`YES`", True, id="code-formatting"),
        pytest.param('"YES"', True, id="quoted"),
        pytest.param(": YES", True, id="leading-colon"),
        pytest.param("!! YES", True, id="leading-exclamation"),
        pytest.param("— YES", True, id="leading-em-dash"),
        pytest.param("NO", False, id="no"),
        pytest.param("no", False, id="no-lowercase"),
        pytest.param("NO.", False, id="no-period"),
        pytest.param("**NO**", False, id="no-markdown"),
        pytest.param("Verdict: NO", False, id="no-with-label"),
        pytest.param(
            "NO. The existing answer was YES, but this context contradicts the response.",
            False,
            id="no-existing-answer-was-yes",
        ),
        pytest.param(
            "NO, the response does not say yes to the user's question.",
            False,
            id="no-embedded-yes",
        ),
        pytest.param(
            "NO - the response mentions events from yesterday that are not in the context.",
            False,
            id="no-yesterday",
        ),
        pytest.param(
            "NO. The context only describes the eyes of the patient.",
            False,
            id="no-eyes",
        ),
        pytest.param("NO. The answer is not yes.", False, id="no-negated-yes"),
        pytest.param("yesterday", None, id="yesterday"),
        pytest.param("eyes", None, id="eyes"),
        pytest.param("not yes", None, id="not-yes"),
        pytest.param("YES or NO", None, id="ambiguous-or"),
        pytest.param("YES/NO", None, id="ambiguous-slash"),
        pytest.param("YES / NO", None, id="ambiguous-spaced-slash"),
        pytest.param("YES, or NO", None, id="ambiguous-comma-or"),
        pytest.param("YES vs NO", None, id="ambiguous-versus"),
        pytest.param("YES?", None, id="question"),
        pytest.param("**YES?**", None, id="markdown-question"),
        pytest.param("**YES**?", None, id="markdown-question-after"),
        pytest.param("maybe", None, id="unknown"),
        pytest.param("", None, id="empty"),
        pytest.param("   \n\t", None, id="whitespace-only"),
        pytest.param("YESNO", None, id="yes-prefix-of-a-word"),
        pytest.param("The response says yes.", None, id="yes-not-leading"),
        pytest.param(
            "The answer is probably YES, but I am unsure.", None, id="leading-phrase"
        ),
    ],
)
def test_parse_verdict(judge_response: str, expected: bool | None) -> None:
    assert relevancy_module._parse_verdict(judge_response) is expected


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("judge_response", "passing"),
    [
        ("YES", True),
        ("yes.", True),
        ("**YES**", True),
        ("Verdict: YES", True),
        ("Answer: YES", True),
        ("YES, because the context supports the response.", True),
        ("NO", False),
        (
            "NO. The existing answer was YES, but this context contradicts the response.",
            False,
        ),
        ("NO, the response does not say yes to the user's question.", False),
        (
            "NO - the response mentions events from yesterday that are not in the context.",
            False,
        ),
        ("yesterday", False),
    ],
)
def test_relevancy_verdict(
    judge_llm_factory,
    judge_response: str,
    passing: bool,
    use_async: bool,
) -> None:
    evaluator = RelevancyEvaluator(llm=judge_llm_factory(judge_response))

    result = _evaluate(evaluator, use_async)

    assert result == EvaluationResult(
        query=QUERY,
        response=RESPONSE,
        contexts=CONTEXTS,
        passing=passing,
        score=1.0 if passing else 0.0,
        feedback=judge_response,
    )


def test_unparseable_verdict_logs_warning(
    judge_llm_factory, caplog: pytest.LogCaptureFixture
) -> None:
    evaluator = RelevancyEvaluator(llm=judge_llm_factory("yesterday"))

    with caplog.at_level(
        logging.WARNING, logger="llama_index.core.evaluation.relevancy"
    ):
        result = _evaluate(evaluator, use_async=False)

    assert result.passing is False
    assert result.score == 0.0
    assert "could not parse a YES/NO verdict" in caplog.text


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("judge_response", ["YES", "NO", "yesterday", "maybe"])
def test_relevancy_raise_error(
    judge_llm_factory, judge_response: str, use_async: bool
) -> None:
    evaluator = RelevancyEvaluator(
        llm=judge_llm_factory(judge_response), raise_error=True
    )

    if judge_response == "YES":
        assert _evaluate(evaluator, use_async).passing is True
    else:
        with pytest.raises(ValueError, match="The response is invalid"):
            _evaluate(evaluator, use_async)


class _SmallContextMockLLM(MockLLM):
    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(context_window=1500, num_output=100, is_chat_model=False)


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
def test_relevancy_verdict_uses_final_refine_answer(
    monkeypatch: pytest.MonkeyPatch, use_async: bool
) -> None:
    monkeypatch.setattr("llama_index.core.global_tokenizer", mock_tokenizer)
    monkeypatch.setattr(
        Settings,
        "_transformations",
        [TokenTextSplitter(tokenizer=mock_tokenizer, chunk_size=200)],
    )
    monkeypatch.setattr(Settings, "_prompt_helper", None)
    monkeypatch.setattr(Settings, "_chat_prompt_helper", None)
    monkeypatch.setattr(Settings, "_callback_manager", None)

    final_answer = (
        "NO. The existing answer was YES, but this context contradicts the response."
    )
    replies = ["YES", final_answer, final_answer]
    prompts: list[Any] = []

    def _reply(prompt: Any, *args: Any, **kwargs: Any) -> str:
        prompts.append(prompt)
        return replies[min(len(prompts) - 1, len(replies) - 1)]

    monkeypatch.setattr(_SmallContextMockLLM, "predict", Mock(side_effect=_reply))
    monkeypatch.setattr(_SmallContextMockLLM, "apredict", AsyncMock(side_effect=_reply))

    evaluator = RelevancyEvaluator(llm=_SmallContextMockLLM())
    kwargs: dict[str, Any] = {
        "query": QUERY,
        "response": RESPONSE,
        "contexts": [
            "The revenue was 10. " * 150,
            "The profit was 50. " * 150,
            "The revenue was 10 dollars. " * 100,
        ],
    }
    if use_async:
        result = asyncio.run(evaluator.aevaluate(**kwargs))
    else:
        result = evaluator.evaluate(**kwargs)

    assert len(prompts) >= 2
    assert any(
        "existing YES/NO answer" in getattr(prompt, "template", "")
        for prompt in prompts[1:]
    )
    assert result.passing is False
    assert result.score == 0.0
    assert result.feedback == final_answer


@pytest.mark.parametrize(
    ("judge_response", "expected"),
    [
        ("The response matches the context.\nAnswer: YES", True),
        ("The response contradicts the context.\nVerdict: NO", False),
        ("The response is unclear.\nAnswer: YES or NO", None),
        ("Yes and no.", None),
        ("YES and the context supports it.", True),
    ],
)
def test_parse_verdict_labelled_last_line(
    judge_response: str, expected: bool | None
) -> None:
    """Reasoning-first templates can put the verdict on a labelled last line."""
    assert relevancy_module._parse_verdict(judge_response) is expected


@pytest.mark.parametrize(
    ("judge_response", "expected"),
    [
        ("Yes, and no unsupported claims.", True),
        ("No, and no part of the context supports it.", False),
        ("Yes and no.", None),
        ("Yes and no, it depends.", None),
        ("YES or NO", None),
        ("YES/NO", None),
        ("YES vs. NO", None),
    ],
)
def test_parse_verdict_and_alternatives(
    judge_response: str, expected: bool | None
) -> None:
    """'and' is an ambiguity marker only when it ends the verdict clause."""
    assert relevancy_module._parse_verdict(judge_response) is expected

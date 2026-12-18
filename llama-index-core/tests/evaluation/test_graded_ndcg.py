import asyncio
import math

import pytest
from llama_index.core.evaluation.retrieval.base import (
    BaseRetrievalEvaluator,
    RetrievalEvalMode,
)
from llama_index.core.evaluation.retrieval.metrics import GradedNDCG, NDCG


@pytest.mark.parametrize(
    ("ranking", "expected"),
    [
        (["A", "B"], 1.0),
        (["B", "A"], (1 + 3 / math.log2(3)) / (3 + 1 / math.log2(3))),
        (["A", "C"], 3 / (3 + 1 / math.log2(3))),
        (["A", "A", "B"], 3 / (3 + 1 / math.log2(3))),
        (["A"], 3 / (3 + 1 / math.log2(3))),
        ([], 0.0),
        (["unknown"], 0.0),
    ],
)
def test_graded_ndcg_rankings(ranking, expected):
    result = GradedNDCG(cutoff=2).compute(
        retrieved_ids=ranking, expected_relevance={"A": 3, "B": 1, "C": 0}
    )
    assert result.score == pytest.approx(expected)


@pytest.mark.parametrize("grade", [-1, float("nan"), float("inf"), -float("inf")])
def test_invalid_grade(grade):
    with pytest.raises(ValueError, match="finite and nonnegative"):
        GradedNDCG().compute(retrieved_ids=["A"], expected_relevance={"A": grade})


@pytest.mark.parametrize("cutoff", [0, -1, 1.5, True])
def test_invalid_cutoff(cutoff):
    with pytest.raises(ValueError):
        GradedNDCG(cutoff=cutoff)


@pytest.mark.parametrize("grades", [{}, {"A": 0}])
def test_no_positive_judgments(grades):
    assert (
        GradedNDCG().compute(retrieved_ids=["A"], expected_relevance=grades).score == 0
    )


def test_large_finite_grades():
    assert (
        GradedNDCG()
        .compute(
            retrieved_ids=["A", "B"],
            expected_relevance={"A": 1.7e308, "B": 1.7e308},
        )
        .score
        == 1
    )


def test_missing_grades():
    with pytest.raises(ValueError, match="Expected relevance"):
        GradedNDCG().compute(retrieved_ids=["A"])


class StaticEvaluator(BaseRetrievalEvaluator):
    async def _aget_retrieved_ids_and_texts(self, query, mode=RetrievalEvalMode.TEXT):
        return ["B", "A"], ["related", "supporting"]


def test_evaluator_registry_and_sync_async_paths():
    evaluator = StaticEvaluator.from_metric_names(["ndcg", "graded_ndcg"])
    kwargs = dict(
        query="question", expected_ids=["A", "B"], expected_relevance={"A": 3, "B": 1}
    )
    sync = evaluator.evaluate(**kwargs).metric_vals_dict
    asynchronous = asyncio.run(evaluator.aevaluate(**kwargs)).metric_vals_dict
    assert sync == asynchronous
    assert sync["ndcg"] == 1.0
    assert sync["graded_ndcg"] == pytest.approx(
        (1 + 3 / math.log2(3)) / (3 + 1 / math.log2(3))
    )


def test_legacy_metric_does_not_require_grades():
    evaluator = StaticEvaluator(metrics=[NDCG()])
    assert evaluator.evaluate("question", ["A", "B"]).metric_vals_dict == {"ndcg": 1.0}

"""Offline tests for dataset-level retrieval evaluation."""

import asyncio
import sys

import pytest

from llama_index.core.bridge.pydantic import PrivateAttr
from llama_index.core.evaluation import (
    BaseRetrievalEvaluator,
    RetrievalEvalCase,
    RetrievalEvalRunner,
    get_retrieval_results_df,
)
from llama_index.core.evaluation.retrieval.base import RetrievalEvalMode


class StubEvaluator(BaseRetrievalEvaluator):
    _active: int = PrivateAttr(default=0)
    _peak: int = PrivateAttr(default=0)

    async def _aget_retrieved_ids_and_texts(self, query, mode=RetrievalEvalMode.TEXT):
        self._active += 1
        self._peak = max(self._peak, self._active)
        try:
            await asyncio.sleep(0.001)
            if query == "failure":
                raise ValueError("retrieval failed")
            ids = {"empty": [], "miss": ["other"], "partial": ["a"], "hit": ["a", "b"]}[
                query
            ]
            return ids, ids
        finally:
            self._active -= 1


@pytest.mark.asyncio
async def test_batch_order_concurrency_failures_and_summary():
    evaluator = StubEvaluator.from_metric_names(["hit_rate", "mrr"])
    cases = [
        RetrievalEvalCase(query, ["a", "b"])
        for query in ("hit", "failure", "empty", "miss", "partial")
    ]
    report = await RetrievalEvalRunner(evaluator, workers=2).aevaluate(cases)
    assert [outcome.case.query for outcome in report.outcomes] == [
        case.query for case in cases
    ]
    assert evaluator._peak <= 2
    assert [outcome.label for outcome in report.outcomes] == [
        "all_retrieved",
        "error",
        "nothing_retrieved",
        "no_expected_id_retrieved",
        "some_retrieved",
    ]
    assert "retrieval failed" in report.outcomes[1].error
    assert report.outcomes[2].result.metric_dict == {}
    assert report.aggregate()["hit_rate"] == {
        "mean": pytest.approx(2 / 3),
        "median": 1.0,
        "count": 3,
    }
    frame = report.to_dataframe()
    assert frame["query"].tolist() == [case.query for case in cases]
    assert len(get_retrieval_results_df(["stub"], [report.scored_results])) == 1


@pytest.mark.asyncio
async def test_empty_retrieval_default_is_unchanged():
    evaluator = StubEvaluator.from_metric_names(["hit_rate"])
    with pytest.raises(ValueError):
        await evaluator.aevaluate(query="empty", expected_ids=["a"])


def test_workers_must_be_positive():
    with pytest.raises(ValueError):
        RetrievalEvalRunner(StubEvaluator.from_metric_names(["hit_rate"]), workers=0)


@pytest.mark.asyncio
async def test_all_unscored_and_optional_pandas(monkeypatch):
    evaluator = StubEvaluator.from_metric_names(["hit_rate"])
    report = await RetrievalEvalRunner(evaluator).aevaluate(
        [RetrievalEvalCase("empty", ["a"]), RetrievalEvalCase("failure", ["a"])]
    )
    assert report.aggregate() == {}
    assert report.scored_results == []
    monkeypatch.setitem(sys.modules, "pandas", None)
    with pytest.raises(ImportError, match="Install pandas"):
        report.to_dataframe()

import asyncio
import sys
from typing import Any, Dict, List, Optional

import pytest
from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.evaluation import (
    HitRate,
    MRR,
    RetrievalEvalRecord,
    RetrievalEvalRunner,
    RetrievalFailureLabel,
    RetrieverEvaluator,
)
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode


class StubRetriever(BaseRetriever):
    def __init__(
        self,
        responses: Dict[str, List[str]],
        delays: Optional[Dict[str, float]] = None,
        errors: Optional[Dict[str, Exception]] = None,
    ) -> None:
        super().__init__()
        self.responses = responses
        self.delays = delays or {}
        self.errors = errors or {}
        self.active = 0
        self.max_active = 0

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        return self._nodes_for(query_bundle.query_str)

    async def _aretrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            delay = self.delays.get(query_bundle.query_str, 0.0)
            if delay:
                await asyncio.sleep(delay)
            if query_bundle.query_str in self.errors:
                raise self.errors[query_bundle.query_str]
            return self._nodes_for(query_bundle.query_str)
        finally:
            self.active -= 1

    def _nodes_for(self, query: str) -> List[NodeWithScore]:
        return [
            NodeWithScore(node=TextNode(id_=node_id, text=f"text-{node_id}"), score=1.0)
            for node_id in self.responses.get(query, [])
        ]


def make_evaluator(retriever: StubRetriever) -> RetrieverEvaluator:
    return RetrieverEvaluator(
        metrics=[HitRate(), MRR()],
        retriever=retriever,
    )


def make_records() -> List[RetrievalEvalRecord]:
    return [
        RetrievalEvalRecord(query="q1", expected_ids=["a"]),
        RetrievalEvalRecord(query="q2", expected_ids=["a"]),
        RetrievalEvalRecord(query="q3", expected_ids=["b"]),
    ]


def test_evaluate_dataset_preserves_input_order() -> None:
    retriever = StubRetriever(
        responses={"q1": ["a"], "q2": ["b"], "q3": ["c"]},
        delays={"q1": 0.02, "q2": 0.0, "q3": 0.01},
    )
    runner = RetrievalEvalRunner(make_evaluator(retriever), workers=3)

    report = runner.evaluate_dataset(make_records())

    assert [outcome.result.query for outcome in report.outcomes] == [
        "q1",
        "q2",
        "q3",
    ]


@pytest.mark.asyncio
async def test_aevaluate_dataset_respects_worker_limit() -> None:
    retriever = StubRetriever(
        responses={f"q{i}": ["a"] for i in range(6)},
        delays={f"q{i}": 0.02 for i in range(6)},
    )
    runner = RetrievalEvalRunner(make_evaluator(retriever), workers=2)
    records = [RetrievalEvalRecord(query=f"q{i}", expected_ids=["a"]) for i in range(6)]

    report = await runner.aevaluate_dataset(records)

    assert len(report.outcomes) == 6
    assert 1 < retriever.max_active <= 2


def test_mapping_records_and_expected_texts() -> None:
    retriever = StubRetriever(responses={"q1": ["a"]})
    runner = RetrievalEvalRunner(make_evaluator(retriever), workers=1)
    records = [{"query": "q1", "expected_ids": ["a"], "expected_texts": ["text-a"]}]

    report = runner.evaluate_dataset(records)

    assert report.results[0].expected_texts == ["text-a"]
    assert report.num_scored == 1


def test_invalid_records() -> None:
    retriever = StubRetriever(responses={})
    runner = RetrievalEvalRunner(make_evaluator(retriever), workers=1)
    not_a_record: List[Any] = [("q1", ["a"])]

    with pytest.raises(TypeError, match="RetrievalEvalRecord"):
        runner.evaluate_dataset(not_a_record)
    with pytest.raises(ValueError, match="expected_ids"):
        runner.evaluate_dataset([{"query": "q1"}])


def test_show_progress_returns_results() -> None:
    retriever = StubRetriever(responses={"q1": ["a"]})
    runner = RetrievalEvalRunner(
        make_evaluator(retriever), workers=1, show_progress=True
    )
    records = [RetrievalEvalRecord(query="q1", expected_ids=["a"])]

    report = runner.evaluate_dataset(records)

    assert report.num_scored == 1


def test_empty_retrieval_is_unscored() -> None:
    retriever = StubRetriever(responses={"q1": ["a"], "q2": []})
    runner = RetrievalEvalRunner(make_evaluator(retriever), workers=2)
    records = [
        RetrievalEvalRecord(query="q1", expected_ids=["a"]),
        RetrievalEvalRecord(query="q2", expected_ids=["b"]),
    ]

    report = runner.evaluate_dataset(records)

    assert len(report.results) == 2
    assert report.outcomes[1].label == RetrievalFailureLabel.NOTHING_RETRIEVED
    assert report.outcomes[1].error is None
    assert report.outcomes[1].result.retrieved_ids == []
    assert report.outcomes[1].result.metric_dict == {}
    assert report.outcomes[1].scored is False
    assert report.num_scored == 1
    assert report.num_unscored == 1
    assert report.metric_aggregates["hit_rate"].num_scored == 1
    assert report.metric_aggregates["hit_rate"].mean == pytest.approx(1.0)


def test_raising_retriever_does_not_stop_run() -> None:
    retriever = StubRetriever(
        responses={"q1": ["a"], "q2": ["b"], "q3": ["c"]},
        errors={"q2": RuntimeError("boom")},
    )
    runner = RetrievalEvalRunner(make_evaluator(retriever), workers=2)

    report = runner.evaluate_dataset(make_records())

    assert len(report.outcomes) == 3
    assert report.outcomes[1].error == "RuntimeError: boom"
    assert report.outcomes[1].label == RetrievalFailureLabel.NOTHING_RETRIEVED
    assert report.outcomes[1].scored is False
    assert report.num_scored == 2
    assert report.num_unscored == 1


def test_aggregates_match_hand_calculation() -> None:
    retriever = StubRetriever(responses={"q1": ["a"], "q2": ["b", "a"], "q3": ["c"]})
    runner = RetrievalEvalRunner(make_evaluator(retriever), workers=2)

    report = runner.evaluate_dataset(make_records())

    hit_rate = report.metric_aggregates["hit_rate"]
    assert hit_rate.mean == pytest.approx(2 / 3)
    assert hit_rate.median == pytest.approx(1.0)
    assert hit_rate.num_scored == 3

    mrr = report.metric_aggregates["mrr"]
    assert mrr.mean == pytest.approx(0.5)
    assert mrr.median == pytest.approx(0.5)
    assert mrr.num_scored == 3


def test_failure_labels() -> None:
    retriever = StubRetriever(
        responses={
            "empty": [],
            "none": ["x"],
            "some": ["a", "x"],
            "all": ["a", "b"],
        }
    )
    runner = RetrievalEvalRunner(make_evaluator(retriever), workers=2)
    records = [
        RetrievalEvalRecord(query="empty", expected_ids=["a"]),
        RetrievalEvalRecord(query="none", expected_ids=["a"]),
        RetrievalEvalRecord(query="some", expected_ids=["a", "b"]),
        RetrievalEvalRecord(query="all", expected_ids=["a", "b"]),
    ]

    report = runner.evaluate_dataset(records)

    assert [outcome.label for outcome in report.outcomes] == [
        RetrievalFailureLabel.NOTHING_RETRIEVED,
        RetrievalFailureLabel.NO_EXPECTED_ID_RETRIEVED,
        RetrievalFailureLabel.SOME_RETRIEVED,
        RetrievalFailureLabel.ALL_RETRIEVED,
    ]
    assert report.label_counts == {
        RetrievalFailureLabel.NOTHING_RETRIEVED: 1,
        RetrievalFailureLabel.NO_EXPECTED_ID_RETRIEVED: 1,
        RetrievalFailureLabel.SOME_RETRIEVED: 1,
        RetrievalFailureLabel.ALL_RETRIEVED: 1,
    }


def test_to_dataframe() -> None:
    pd = pytest.importorskip("pandas")
    retriever = StubRetriever(responses={"q1": ["a"], "q2": []})
    runner = RetrievalEvalRunner(make_evaluator(retriever), workers=2)
    records = [
        RetrievalEvalRecord(query="q1", expected_ids=["a"]),
        RetrievalEvalRecord(query="q2", expected_ids=["b"]),
    ]

    report = runner.evaluate_dataset(records)
    dataframe = report.to_dataframe()

    assert len(dataframe) == 2
    assert list(dataframe["query"]) == ["q1", "q2"]
    assert dataframe.loc[0, "failure_label"] == "all_retrieved"
    assert bool(dataframe.loc[0, "scored"]) is True
    assert dataframe.loc[0, "hit_rate"] == pytest.approx(1.0)
    assert dataframe.loc[1, "failure_label"] == "nothing_retrieved"
    assert pd.isna(dataframe.loc[1, "hit_rate"])


def test_to_retrieval_results_df() -> None:
    pytest.importorskip("pandas")
    retriever = StubRetriever(responses={"q1": ["a"], "q2": ["b", "a"], "q3": ["c"]})
    runner = RetrievalEvalRunner(make_evaluator(retriever), workers=2)

    report = runner.evaluate_dataset(make_records())
    dataframe = report.to_retrieval_results_df(name="stub")

    assert dataframe.loc[0, "retrievers"] == "stub"
    assert dataframe.loc[0, "hit_rate"] == pytest.approx(2 / 3)
    assert dataframe.loc[0, "mrr"] == pytest.approx(0.5)


def test_to_dataframe_requires_pandas(monkeypatch: pytest.MonkeyPatch) -> None:
    retriever = StubRetriever(responses={"q1": ["a"]})
    runner = RetrievalEvalRunner(make_evaluator(retriever), workers=2)
    report = runner.evaluate_dataset(
        [RetrievalEvalRecord(query="q1", expected_ids=["a"])]
    )
    monkeypatch.setitem(sys.modules, "pandas", None)

    with pytest.raises(ImportError, match="pandas is required"):
        report.to_dataframe()


def test_empty_dataset() -> None:
    retriever = StubRetriever(responses={})
    runner = RetrievalEvalRunner(make_evaluator(retriever), workers=2)

    report = runner.evaluate_dataset([])

    assert report.outcomes == []
    assert report.num_scored == 0
    assert report.num_unscored == 0
    for aggregate in report.metric_aggregates.values():
        assert aggregate.mean is None
        assert aggregate.median is None
        assert aggregate.num_scored == 0


def test_invalid_workers() -> None:
    retriever = StubRetriever(responses={})
    with pytest.raises(ValueError, match="workers"):
        RetrievalEvalRunner(make_evaluator(retriever), workers=0)


def test_record_validation() -> None:
    with pytest.raises(ValueError, match="query"):
        RetrievalEvalRecord(query="", expected_ids=["a"])
    with pytest.raises(ValueError, match="expected_ids"):
        RetrievalEvalRecord(query="q", expected_ids=[])
    with pytest.raises(ValueError, match="same length"):
        RetrievalEvalRecord(query="q", expected_ids=["a"], expected_texts=["a", "b"])

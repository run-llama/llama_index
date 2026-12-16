"""Dataset-level retrieval evaluation."""

import asyncio
import statistics
import time
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

from llama_index.core.async_utils import asyncio_run, get_asyncio_module
from llama_index.core.evaluation.retrieval.base import (
    BaseRetrievalEvaluator,
    RetrievalEvalResult,
)

_EMPTY_RETRIEVAL_ERROR = "Retrieved ids and expected ids must be provided"


class RetrievalFailureLabel(str, Enum):
    """Deterministic label for a single retrieval evaluation."""

    NOTHING_RETRIEVED = "nothing_retrieved"
    NO_EXPECTED_ID_RETRIEVED = "no_expected_id_retrieved"
    SOME_RETRIEVED = "some_retrieved"
    ALL_RETRIEVED = "all_retrieved"


@dataclass(frozen=True)
class RetrievalEvalRecord:
    """
    A single labelled query for dataset-level retrieval evaluation.

    Attributes:
        query (str): Query string.
        expected_ids (Sequence[str]): Ground-truth node IDs.
        expected_texts (Optional[Sequence[str]]): Ground-truth texts aligned with
            ``expected_ids``.

    """

    query: str
    expected_ids: Sequence[str]
    expected_texts: Optional[Sequence[str]] = None

    def __post_init__(self) -> None:
        """Validate the record."""
        if not self.query:
            raise ValueError("query must be a non-empty string")
        if not self.expected_ids:
            raise ValueError("expected_ids must not be empty")
        if self.expected_texts is not None and len(self.expected_texts) != len(
            self.expected_ids
        ):
            raise ValueError("expected_texts must have the same length as expected_ids")


@dataclass(frozen=True)
class RetrievalMetricAggregate:
    """
    Aggregate scores for one retrieval metric.

    Attributes:
        mean (Optional[float]): Mean over scored queries, or ``None`` if no
            query was scored.
        median (Optional[float]): Median over scored queries, or ``None`` if no
            query was scored.
        num_scored (int): Number of queries that produced a score for this
            metric.

    """

    mean: Optional[float]
    median: Optional[float]
    num_scored: int


@dataclass(frozen=True)
class RetrievalEvalOutcome:
    """
    Per-query outcome, including failures.

    Attributes:
        result (RetrievalEvalResult): Evaluation result. When retrieval raises,
            this is a placeholder with empty retrieved IDs and metrics.
        label (RetrievalFailureLabel): Failure label computed from node IDs.
        latency_ms (float): Wall-clock evaluation time in milliseconds.
        error (Optional[str]): Error type and message when evaluation raised.

    """

    result: RetrievalEvalResult
    label: RetrievalFailureLabel
    latency_ms: float
    error: Optional[str] = None

    @property
    def scored(self) -> bool:
        """Whether at least one metric produced a score for this query."""
        return bool(self.result.metric_dict)


@dataclass(frozen=True)
class RetrievalEvalReport:
    """
    Dataset-level retrieval evaluation report.

    Attributes:
        outcomes (List[RetrievalEvalOutcome]): Per-query outcomes in input
            order.
        metric_aggregates (Dict[str, RetrievalMetricAggregate]): Aggregates
            keyed by metric name.

    """

    outcomes: List[RetrievalEvalOutcome]
    metric_aggregates: Dict[str, RetrievalMetricAggregate]

    @property
    def results(self) -> List[RetrievalEvalResult]:
        """Every per-query result, including unscored placeholders."""
        return [outcome.result for outcome in self.outcomes]

    @property
    def scored_results(self) -> List[RetrievalEvalResult]:
        """Results that produced at least one metric score."""
        return [outcome.result for outcome in self.outcomes if outcome.scored]

    @property
    def num_scored(self) -> int:
        """Number of queries that produced at least one metric score."""
        return sum(1 for outcome in self.outcomes if outcome.scored)

    @property
    def num_unscored(self) -> int:
        """Number of queries that produced no metric scores."""
        return len(self.outcomes) - self.num_scored

    @property
    def label_counts(self) -> Dict[RetrievalFailureLabel, int]:
        """Number of queries per failure label."""
        counts: Dict[RetrievalFailureLabel, int] = dict.fromkeys(
            RetrievalFailureLabel, 0
        )
        for outcome in self.outcomes:
            counts[outcome.label] += 1
        return counts

    def to_dataframe(self) -> Any:
        """
        Convert the per-query outcomes to a pandas DataFrame.

        pandas is optional and imported lazily.
        """
        try:
            import pandas as pd
        except ImportError:
            raise ImportError(
                "pandas is required for this function. "
                "Please install it with `pip install pandas`."
            )

        rows = []
        for outcome in self.outcomes:
            row = {
                "query": outcome.result.query,
                "expected_ids": list(outcome.result.expected_ids),
                "retrieved_ids": list(outcome.result.retrieved_ids),
                "failure_label": outcome.label.value,
                "scored": outcome.scored,
                "error": outcome.error,
                "latency_ms": outcome.latency_ms,
            }
            row.update(outcome.result.metric_vals_dict)
            rows.append(row)

        columns = [
            "query",
            "expected_ids",
            "retrieved_ids",
            "failure_label",
            "scored",
            "error",
            "latency_ms",
            *self.metric_aggregates.keys(),
        ]
        return pd.DataFrame(rows, columns=columns)

    def to_retrieval_results_df(
        self,
        name: str = "retriever",
        metric_keys: Optional[List[str]] = None,
    ) -> Any:
        """
        Build the summary DataFrame used by ``get_retrieval_results_df``.

        Only scored results are included, since unscored queries have no metric
        values. By default, all metrics configured on the evaluator are
        included. pandas is optional and imported lazily by
        ``get_retrieval_results_df``.
        """
        from llama_index.core.evaluation.notebook_utils import (
            get_retrieval_results_df,
        )

        metric_keys = metric_keys or list(self.metric_aggregates.keys())
        return get_retrieval_results_df(
            [name], [self.scored_results], metric_keys=metric_keys
        )


class RetrievalEvalRunner:
    """
    Run retrieval evaluation over a labelled dataset.

    Args:
        evaluator (BaseRetrievalEvaluator): Evaluator used for each query.
            ``RetrieverEvaluator`` is the usual choice.
        workers (int): Maximum number of concurrent evaluations. Defaults to 4.
        show_progress (bool): Whether to show a progress bar. Defaults to False.

    """

    def __init__(
        self,
        evaluator: BaseRetrievalEvaluator,
        workers: int = 4,
        show_progress: bool = False,
    ) -> None:
        if workers < 1:
            raise ValueError("workers must be at least 1")

        self.evaluator = evaluator
        self.workers = workers
        self.show_progress = show_progress
        self._asyncio_mod = get_asyncio_module(show_progress=show_progress)

    async def aevaluate_dataset(
        self,
        records: Iterable[Union[RetrievalEvalRecord, Mapping[str, Any]]],
    ) -> RetrievalEvalReport:
        """
        Evaluate records concurrently and return a report.

        Each item can be a :class:`RetrievalEvalRecord` or a mapping with
        ``query`` and ``expected_ids`` keys, plus optional ``expected_texts``.
        Results are returned in input order. A query that retrieves nothing or
        raises does not stop the run; it is recorded as an unscored outcome.
        """
        record_list = [_normalize_record(record) for record in records]
        semaphore = asyncio.Semaphore(self.workers)
        tasks = [self._aevaluate_record(record, semaphore) for record in record_list]
        outcomes = await self._asyncio_mod.gather(*tasks)
        return self._build_report(outcomes)

    def evaluate_dataset(
        self,
        records: Iterable[Union[RetrievalEvalRecord, Mapping[str, Any]]],
    ) -> RetrievalEvalReport:
        """Synchronous version of :meth:`aevaluate_dataset`."""
        return asyncio_run(self.aevaluate_dataset(records))

    async def _aevaluate_record(
        self,
        record: RetrievalEvalRecord,
        semaphore: asyncio.Semaphore,
    ) -> RetrievalEvalOutcome:
        """Evaluate one record, converting failures into outcomes."""
        async with semaphore:
            start = time.perf_counter()
            error: Optional[str] = None
            try:
                result = await self.evaluator.aevaluate(
                    query=record.query,
                    expected_ids=list(record.expected_ids),
                    expected_texts=(
                        list(record.expected_texts)
                        if record.expected_texts is not None
                        else None
                    ),
                )
            except Exception as exc:
                # Empty retrieval makes the ID-based metrics raise. Treat it as
                # an unscored outcome rather than a run-ending error.
                if not _is_empty_retrieval_error(exc):
                    error = f"{type(exc).__name__}: {exc}"
                result = RetrievalEvalResult(
                    query=record.query,
                    expected_ids=list(record.expected_ids),
                    expected_texts=(
                        list(record.expected_texts)
                        if record.expected_texts is not None
                        else None
                    ),
                    retrieved_ids=[],
                    retrieved_texts=[],
                    metric_dict={},
                )
            latency_ms = (time.perf_counter() - start) * 1000

        return RetrievalEvalOutcome(
            result=result,
            label=_get_failure_label(result),
            latency_ms=latency_ms,
            error=error,
        )

    def _build_report(
        self, outcomes: List[RetrievalEvalOutcome]
    ) -> RetrievalEvalReport:
        """Aggregate per-query outcomes by metric."""
        aggregates: Dict[str, RetrievalMetricAggregate] = {}
        for metric in self.evaluator.metrics:
            scores = [
                outcome.result.metric_vals_dict[metric.metric_name]
                for outcome in outcomes
                if metric.metric_name in outcome.result.metric_vals_dict
            ]
            aggregates[metric.metric_name] = RetrievalMetricAggregate(
                mean=statistics.mean(scores) if scores else None,
                median=statistics.median(scores) if scores else None,
                num_scored=len(scores),
            )

        return RetrievalEvalReport(
            outcomes=outcomes,
            metric_aggregates=aggregates,
        )


def _normalize_record(
    record: Union[RetrievalEvalRecord, Mapping[str, Any]],
) -> RetrievalEvalRecord:
    """Normalize a record mapping into a RetrievalEvalRecord."""
    if isinstance(record, RetrievalEvalRecord):
        return record
    if isinstance(record, Mapping):
        try:
            return RetrievalEvalRecord(
                query=record["query"],
                expected_ids=record["expected_ids"],
                expected_texts=record.get("expected_texts"),
            )
        except KeyError as exc:
            raise ValueError(f"record is missing required key {exc}") from exc
    raise TypeError(
        "records must be RetrievalEvalRecord instances or mappings with "
        "'query' and 'expected_ids' keys"
    )


def _is_empty_retrieval_error(exc: Exception) -> bool:
    """Whether an exception came from scoring an empty retrieval."""
    return isinstance(exc, ValueError) and _EMPTY_RETRIEVAL_ERROR in str(exc)


def _get_failure_label(result: RetrievalEvalResult) -> RetrievalFailureLabel:
    """Compute a deterministic failure label from node IDs."""
    if not result.retrieved_ids:
        return RetrievalFailureLabel.NOTHING_RETRIEVED

    expected_ids = set(result.expected_ids)
    retrieved_ids = set(result.retrieved_ids)
    if not expected_ids or not expected_ids & retrieved_ids:
        return RetrievalFailureLabel.NO_EXPECTED_ID_RETRIEVED
    if expected_ids <= retrieved_ids:
        return RetrievalFailureLabel.ALL_RETRIEVED
    return RetrievalFailureLabel.SOME_RETRIEVED

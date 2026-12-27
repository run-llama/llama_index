"""Batch retrieval evaluation with per-query outcomes."""

import asyncio
from dataclasses import dataclass
from statistics import mean, median
from typing import Any, Iterable, List, Optional

from llama_index.core.evaluation.retrieval.base import (
    BaseRetrievalEvaluator,
    RetrievalEvalResult,
)


@dataclass
class RetrievalEvalCase:
    """A query and its expected document IDs and optional texts."""

    query: str
    expected_ids: List[str]
    expected_texts: Optional[List[str]] = None


@dataclass
class RetrievalEvalOutcome:
    """A scored result, an unscored empty retrieval, or an exception."""

    case: RetrievalEvalCase
    label: str
    result: Optional[RetrievalEvalResult] = None
    error: Optional[str] = None


def _label(expected_ids: List[str], retrieved_ids: List[str]) -> str:
    if not retrieved_ids:
        return "nothing_retrieved"
    expected = set(expected_ids)
    if not expected:
        return "no_expected_ids"
    matched = expected.intersection(retrieved_ids)
    if not matched:
        return "no_expected_id_retrieved"
    return "all_retrieved" if matched == expected else "some_retrieved"


@dataclass
class RetrievalEvalReport:
    """Ordered query outcomes and per-metric summaries."""

    outcomes: List[RetrievalEvalOutcome]

    @property
    def scored_results(self) -> List[RetrievalEvalResult]:
        """Results with metrics, for use with get_retrieval_results_df."""
        return [
            o.result
            for o in self.outcomes
            if o.result is not None and o.result.metric_dict
        ]

    def aggregate(self) -> dict[str, dict[str, float | int]]:
        """Return the mean, median, and scored query count for each metric."""
        scores: dict[str, List[float]] = {}
        for result in self.scored_results:
            for name, score in result.metric_vals_dict.items():
                scores.setdefault(name, []).append(score)
        return {
            name: {"mean": mean(values), "median": median(values), "count": len(values)}
            for name, values in scores.items()
        }

    def to_dataframe(self) -> Any:
        """Return one row per query; requires the optional pandas package."""
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError(
                "Install pandas to export retrieval evaluation results"
            ) from exc
        rows = []
        for outcome in self.outcomes:
            row: dict[str, Any] = {
                "query": outcome.case.query,
                "label": outcome.label,
                "error": outcome.error,
            }
            if outcome.result is not None:
                row.update(outcome.result.metric_vals_dict)
            rows.append(row)
        return pd.DataFrame(rows)


class RetrievalEvalRunner:
    """Evaluate a dataset with bounded concurrency and isolated failures."""

    def __init__(self, evaluator: BaseRetrievalEvaluator, workers: int = 4) -> None:
        if workers < 1:
            raise ValueError("workers must be at least 1")
        self.evaluator = evaluator
        self.workers = workers

    async def aevaluate(
        self, cases: Iterable[RetrievalEvalCase]
    ) -> RetrievalEvalReport:
        """Run cases concurrently and return outcomes in their original order."""
        semaphore = asyncio.Semaphore(self.workers)

        async def run(case: RetrievalEvalCase) -> RetrievalEvalOutcome:
            async with semaphore:
                try:
                    result = await self.evaluator.aevaluate(
                        query=case.query,
                        expected_ids=case.expected_ids,
                        expected_texts=case.expected_texts,
                        allow_empty_retrieval=True,
                    )
                    return RetrievalEvalOutcome(
                        case, _label(case.expected_ids, result.retrieved_ids), result
                    )
                except Exception as exc:
                    return RetrievalEvalOutcome(
                        case, "error", error=f"{type(exc).__name__}: {exc}"
                    )

        return RetrievalEvalReport(
            list(await asyncio.gather(*(run(case) for case in cases)))
        )

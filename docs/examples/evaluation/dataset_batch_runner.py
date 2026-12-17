"""Dataset-level retrieval evaluation batch runner (#24723).

After ``aevaluate_dataset`` was removed there is no built-in way to run a whole
retrieval dataset and get one aggregate report with explicit failure labels.
Evaluating records one at a time makes it easy to miss the difference between
"retriever returned nothing", "evaluation timed out" and "the evaluator threw".

This module is stdlib-only and deliberately transport-agnostic: pass any
``retrieve_fn`` (a LlamaIndex retriever, an HTTP client, or a stub) and get a
``BatchReport`` with counts, aggregates and a Markdown rendering.

Run:
    python docs/examples/evaluation/dataset_batch_runner.py --demo
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Iterable, Sequence


class FailureLabel(str, Enum):
    OK = "ok"
    NO_CONTEXT = "no_context"
    LOW_RELEVANCE = "low_relevance"
    TIMEOUT = "timeout"
    PARSE_ERROR = "parse_error"
    EXCEPTION = "exception"


@dataclass
class EvalRecord:
    query: str
    expected_ids: Sequence[str]
    retrieved_ids: Sequence[str] = field(default_factory=list)
    latency_ms: float = 0.0
    label: FailureLabel = FailureLabel.OK
    detail: str = ""

    @property
    def recall(self) -> float:
        if not self.expected_ids:
            return 1.0 if not self.retrieved_ids else 0.0
        hits = len(set(self.expected_ids) & set(self.retrieved_ids))
        return hits / len(set(self.expected_ids))


@dataclass
class BatchReport:
    records: list[EvalRecord] = field(default_factory=list)

    def aggregate(self) -> dict[str, Any]:
        n = len(self.records)
        labels: dict[str, int] = {label.value: 0 for label in FailureLabel}
        for r in self.records:
            labels[r.label.value] += 1
        recalls = [r.recall for r in self.records if r.label is FailureLabel.OK]
        latencies = sorted(r.latency_ms for r in self.records)
        p95 = latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))] if latencies else 0.0
        return {
            "total": n,
            "labels": labels,
            "mean_recall": round(sum(recalls) / len(recalls), 4) if recalls else 0.0,
            "mean_latency_ms": round(sum(latencies) / n, 2) if n else 0.0,
            "p95_latency_ms": round(p95, 2),
            "failed": n - labels[FailureLabel.OK.value],
        }

    def to_markdown(self) -> str:
        a = self.aggregate()
        lines = [
            f"# Retrieval evaluation: {a['total']} records",
            "",
            f"- mean recall: {a['mean_recall']}",
            f"- mean / p95 latency: {a['mean_latency_ms']} / {a['p95_latency_ms']} ms",
            f"- failures: {a['failed']}",
            "",
            "| label | count |",
            "| --- | --- |",
        ]
        for k, v in a["labels"].items():
            lines.append(f"| {k} | {v} |")
        for r in self.records:
            if r.label is not FailureLabel.OK:
                lines.append(f"\n- `{r.label.value}` on {r.query!r}: {r.detail or 'no detail'}")
        return "\n".join(lines)

    def to_json(self) -> str:
        return json.dumps({"aggregate": self.aggregate(),
                           "records": [vars(r) for r in self.records]}, default=str, indent=2)


def run_batch(
    dataset: Iterable[tuple[str, Sequence[str]]],
    retrieve_fn: Callable[[str], Sequence[str]],
    *,
    relevance_threshold: float = 0.5,
    timeout_s: float | None = None,
) -> BatchReport:
    """Evaluate every (query, expected_ids) pair with explicit failure attribution."""
    report = BatchReport()
    for query, expected in dataset:
        start = time.monotonic()
        rec = EvalRecord(query=query, expected_ids=list(expected))
        try:
            if timeout_s is not None and timeout_s <= 0:
                raise TimeoutError("non-positive timeout budget")
            retrieved = retrieve_fn(query)
            rec.retrieved_ids = [str(x) for x in retrieved]
            if not rec.retrieved_ids:
                rec.label = FailureLabel.NO_CONTEXT
            elif rec.recall < relevance_threshold:
                rec.label = FailureLabel.LOW_RELEVANCE
                rec.detail = f"recall={rec.recall:.2f} < {relevance_threshold}"
        except TimeoutError as exc:
            rec.label, rec.detail = FailureLabel.TIMEOUT, str(exc)
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            rec.label, rec.detail = FailureLabel.PARSE_ERROR, str(exc)
        except Exception as exc:
            rec.label, rec.detail = FailureLabel.EXCEPTION, f"{type(exc).__name__}: {exc}"
        rec.latency_ms = (time.monotonic() - start) * 1000
        report.records.append(rec)
    return report


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--demo", action="store_true", help="run on a tiny in-memory dataset")
    p.add_argument("--json", action="store_true", help="emit JSON instead of Markdown")
    args = p.parse_args()
    if not args.demo:
        p.error("pass --demo, or import run_batch and pass your own dataset/retrieve_fn")
    data = [("what is temporal", ["d1"]), ("how to retry", ["d2"]), ("unknown topic", ["d3"])]
    report = run_batch(data, lambda q: ["d1"] if "temporal" in q else [], relevance_threshold=0.5)
    print(report.to_json() if args.json else report.to_markdown())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

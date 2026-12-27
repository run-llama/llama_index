---
title: Usage Pattern (Retrieval)
---

## Evaluate a dataset

Use `RetrievalEvalRunner` to run a retriever against questions and expected document IDs. This example uses an offline stub and requires no model or API key.

```python
import asyncio

from llama_index.core.evaluation import (
    BaseRetrievalEvaluator,
    RetrievalEvalCase,
    RetrievalEvalRunner,
    get_retrieval_results_df,
)


class ExampleEvaluator(BaseRetrievalEvaluator):
    async def _aget_retrieved_ids_and_texts(self, query, mode="text"):
        ids = {"first question": ["doc-1"], "second question": []}[query]
        return ids, ["example text"] * len(ids)


async def main():
    evaluator = ExampleEvaluator.from_metric_names(["hit_rate", "mrr"])
    cases = [
        RetrievalEvalCase("first question", ["doc-1"]),
        RetrievalEvalCase("second question", ["doc-2"]),
    ]
    report = await RetrievalEvalRunner(evaluator, workers=2).aevaluate(cases)
    print(report.aggregate())
    print([(outcome.case.query, outcome.label) for outcome in report.outcomes])

    # Optional: install pandas to view per-query and aggregate tables.
    print(report.to_dataframe())
    print(get_retrieval_results_df(["example"], [report.scored_results]))


asyncio.run(main())
```

For a real application, construct `RetrieverEvaluator.from_metric_names(["hit_rate", "mrr"], retriever=retriever)` and pass that evaluator to the runner. Outcomes preserve input order. Errors are recorded per query; empty retrievals have no metric scores and do not contribute to aggregate statistics. Inspect each outcome's `error` or `label` to diagnose unscored rows.

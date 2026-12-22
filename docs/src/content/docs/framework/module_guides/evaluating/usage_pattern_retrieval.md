---
title: Usage Pattern (Retrieval)
---

## Using `RetrieverEvaluator`

`RetrieverEvaluator` evaluates a single query against a set of ground-truth document IDs.

The standard practice is to specify a set of valid metrics with `from_metric_names`.

```python
from llama_index.core.evaluation import RetrieverEvaluator

# Define a retriever somewhere (e.g. from an index)
# retriever = index.as_retriever(similarity_top_k=2)
retriever = ...

retriever_evaluator = RetrieverEvaluator.from_metric_names(
    ["mrr", "hit_rate"], retriever=retriever
)

eval_result = retriever_evaluator.evaluate(
    query="query",
    expected_ids=["node_id1", "node_id2"],
)
```

## Evaluating Multiple Queries

You can manually create a collection of evaluation records. Each record contains a query and its expected document IDs.

Use `aevaluate` to evaluate records asynchronously, limiting concurrency with an `asyncio.Semaphore`.

```python
import asyncio

eval_records = [
    {
        "query": "What is retrieval augmented generation?",
        "expected_ids": ["node_id1", "node_id2"],
    },
    {
        "query": "How does semantic search work?",
        "expected_ids": ["node_id3"],
    },
]

semaphore = asyncio.Semaphore(4)


async def evaluate_record(record):
    async with semaphore:
        return await retriever_evaluator.aevaluate(
            query=record["query"],
            expected_ids=record["expected_ids"],
        )


eval_results = await asyncio.gather(
    *(evaluate_record(record) for record in eval_records)
)
```

The results are returned in the same order as the input records. Adjust the semaphore limit to control concurrency.

Each record is evaluated independently. This example does not provide dataset-level aggregation or per-record failure handling.

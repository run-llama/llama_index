---
title: Usage Pattern (Retrieval)
---

## Using `RetrieverEvaluator`

This runs evaluation over a single query and ground-truth document set given a retriever.

The standard practice is to specify a set of valid metrics with `from_metric_names`.

```python
from llama_index.core.evaluation import RetrieverEvaluator

# define retriever somewhere (e.g. from index)
# retriever = index.as_retriever(similarity_top_k=2)
retriever = ...

retriever_evaluator = RetrieverEvaluator.from_metric_names(
    ["mrr", "hit_rate"], retriever=retriever
)

eval_result = retriever_evaluator.evaluate(
    query="query", expected_ids=["node_id1", "node_id2"]
)
```

## Evaluating Multiple Queries

You can curate a list of `(query, expected_ids)` pairs and run `RetrieverEvaluator.aevaluate` concurrently with `asyncio.gather`:

```python
import asyncio

eval_samples = [
    ("query 1", ["node_id1", "node_id2"]),
    ("query 2", ["node_id3"]),
]

eval_results = await asyncio.gather(
    *(
        retriever_evaluator.aevaluate(query=query, expected_ids=expected_ids)
        for query, expected_ids in eval_samples
    )
)
```

This evaluates queries concurrently rather than calling `.evaluate` sequentially on each query.


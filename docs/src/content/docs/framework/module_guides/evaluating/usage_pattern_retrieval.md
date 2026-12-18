---
title: Usage Pattern (Retrieval)
---

## Using `RetrieverEvaluator`

`RetrieverEvaluator` scores ranked retrieval results against the expected node IDs for a query. Use `from_metric_names` to choose metrics such as mean reciprocal rank (`mrr`) and whether any expected node was retrieved (`hit_rate`).

This example uses a `SummaryIndex` retriever, which returns the nodes in index order. It needs no model or API key. For an application evaluation, pass the retriever used by your application.

```python
from llama_index.core import SummaryIndex
from llama_index.core.evaluation import RetrieverEvaluator
from llama_index.core.schema import TextNode

nodes = [
    TextNode(id_="mercury", text="Mercury is the closest planet to the Sun."),
    TextNode(id_="saturn", text="Saturn has a prominent ring system."),
]
retriever = SummaryIndex(nodes).as_retriever()
evaluator = RetrieverEvaluator.from_metric_names(
    ["mrr", "hit_rate"], retriever=retriever
)
```

## Evaluating a Set of Queries

Keep one record per question with the IDs of the relevant nodes. Call `evaluate` for each record, or await `aevaluate` when calling from an async application. The following block continues the example above.

```python
examples = [
    ("Which planet is closest to the Sun?", ["mercury"]),
    ("Which planet has a prominent ring system?", ["saturn"]),
]

for question, expected_ids in examples:
    result = evaluator.evaluate(query=question, expected_ids=expected_ids)
    print(result.metric_vals_dict)
# {'mrr': 1.0, 'hit_rate': 1.0}
# {'mrr': 0.5, 'hit_rate': 1.0}
```

Both questions have a hit. The expected node for the second question is at rank two, giving it a reciprocal rank of 0.5.

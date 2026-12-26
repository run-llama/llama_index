import sys
from unittest.mock import Mock

import pytest

from llama_index.core.evaluation.benchmarks.beir import BeirEvaluator
from llama_index.core.schema import NodeWithScore, TextNode


def test_beir_keeps_highest_chunk_score_per_document(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loader = Mock()
    evaluation = Mock()
    monkeypatch.setitem(sys.modules, "beir.datasets.data_loader", loader)
    monkeypatch.setitem(sys.modules, "beir.retrieval.evaluation", evaluation)
    monkeypatch.setattr(
        BeirEvaluator, "_download_datasets", lambda self, datasets: {"test": "."}
    )

    corpus = {key: {"title": key, "text": key} for key in ("a", "b")}
    queries = {"q1": "first", "q2": "second"}
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}}
    loader.GenericDataLoader.return_value.load.return_value = (corpus, queries, qrels)
    evaluate = evaluation.EvaluateRetrieval.evaluate
    evaluate.return_value = ({"NDCG@1": 1}, {"MAP@1": 1}, {"Recall@1": 1}, {"P@1": 1})

    def chunk(doc_id: str, score: float | None) -> NodeWithScore:
        return NodeWithScore(node=TextNode(metadata={"doc_id": doc_id}), score=score)

    retriever = Mock()
    retriever.retrieve.side_effect = [
        [chunk("a", 0.9), chunk("b", 0.6), chunk("a", 0.1)],
        [chunk("a", -0.8), chunk("a", -0.2), chunk("b", 0.0), chunk("a", None)],
    ]

    BeirEvaluator().run(lambda docs: retriever, datasets=["test"], metrics_k_values=[1])

    evaluate.assert_called_once_with(
        qrels, {"q1": {"a": 0.9, "b": 0.6}, "q2": {"a": -0.2, "b": 0.0}}, [1]
    )

"""Test document summary retrievers."""

from typing import List

import numpy as np
import pytest

from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.indices.document_summary.base import (
    DocumentSummaryIndex,
    DocumentSummaryRetrieverMode,
)
from llama_index.core.indices.document_summary.retrievers import (
    DocumentSummaryIndexEmbeddingRetriever,
    DocumentSummaryIndexLLMRetriever,
)
from llama_index.core.postprocessor.node import SimilarityPostprocessor
from llama_index.core.response_synthesizers import get_response_synthesizer
from llama_index.core.schema import Document
from llama_index.core.vector_stores.types import VectorStoreQueryResult
from tests.mock_utils.mock_prompts import MOCK_REFINE_PROMPT, MOCK_TEXT_QA_PROMPT


class KeywordEmbedding(BaseEmbedding):
    """Embeds summaries mentioning "Hello" close to the query, others further away."""

    @classmethod
    def class_name(cls) -> str:
        return "KeywordEmbedding"

    def _get_query_embedding(self, query: str) -> List[float]:
        return [1.0, 0.0]

    async def _aget_query_embedding(self, query: str) -> List[float]:
        return self._get_query_embedding(query)

    def _get_text_embedding(self, text: str) -> List[float]:
        return [1.0, 0.0] if "Hello" in text else [0.6, 0.8]

    async def _aget_text_embedding(self, text: str) -> List[float]:
        return self._get_text_embedding(text)


def test_embedding_retriever(index: DocumentSummaryIndex) -> None:
    retriever = index.as_retriever()
    assert isinstance(retriever, DocumentSummaryIndexEmbeddingRetriever)
    results = retriever.retrieve("Test query")
    assert len(results) == 1
    assert results[0].node.ref_doc_id == "doc_4"

    retriever = index.as_retriever(similarity_top_k=2)
    assert isinstance(retriever, DocumentSummaryIndexEmbeddingRetriever)
    results = retriever.retrieve("Test query")
    assert len(results) == 2
    assert results[0].node.ref_doc_id == "doc_3"
    assert results[1].node.ref_doc_id == "doc_4"


def _keyword_index() -> DocumentSummaryIndex:
    return DocumentSummaryIndex.from_documents(
        [
            Document(text="This is a test.", id_="doc_1"),
            Document(text="Hello world.", id_="doc_2"),
        ],
        response_synthesizer=get_response_synthesizer(
            text_qa_template=MOCK_TEXT_QA_PROMPT,
            refine_template=MOCK_REFINE_PROMPT,
        ),
        summary_query="summary_query",
        embed_model=KeywordEmbedding(),
    )


def test_embedding_retriever_returns_similarity_scores(patch_llm_predictor) -> None:
    retriever = _keyword_index().as_retriever(similarity_top_k=2)
    assert isinstance(retriever, DocumentSummaryIndexEmbeddingRetriever)

    results = retriever.retrieve("Test query")

    # each node carries the similarity score of the summary it was retrieved by
    assert [r.node.ref_doc_id for r in results] == ["doc_2", "doc_1"]
    assert [r.score for r in results] == pytest.approx([1.0, 0.6])


def test_embedding_retriever_accepts_array_similarities(
    patch_llm_predictor, monkeypatch: pytest.MonkeyPatch
) -> None:
    # vector stores such as DocArray return the similarities as a NumPy array
    index = _keyword_index()
    vector_store_cls = type(index.vector_store)
    query = vector_store_cls.query

    def array_query(self, *args, **kwargs):
        result = query(self, *args, **kwargs)
        result.similarities = np.array(result.similarities)
        return result

    monkeypatch.setattr(vector_store_cls, "query", array_query)

    results = index.as_retriever(similarity_top_k=2).retrieve("Test query")

    assert [r.score for r in results] == pytest.approx([1.0, 0.6])


def test_embedding_retriever_treats_nan_as_missing(
    patch_llm_predictor, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = _keyword_index()
    result = VectorStoreQueryResult(
        ids=index.index_struct.summary_ids, similarities=[1.0, float("nan")]
    )
    monkeypatch.setattr(type(index.vector_store), "query", lambda *_: result)
    results = index.as_retriever(similarity_top_k=2).retrieve("Test query")

    assert [r.score for r in results] == [1.0, None]
    cutoff = SimilarityPostprocessor(similarity_cutoff=0.99)
    assert cutoff.postprocess_nodes(results) == results[:1]


def test_llm_retriever(
    index: DocumentSummaryIndex,
) -> None:
    retriever = index.as_retriever(retriever_mode=DocumentSummaryRetrieverMode.LLM)
    assert isinstance(retriever, DocumentSummaryIndexLLMRetriever)
    results = retriever.retrieve("Test query")
    assert len(results) == 1

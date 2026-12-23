"""Test document summary retrievers."""

from typing import List, Tuple

import pytest
from llama_index.core.indices.document_summary.base import (
    DocumentSummaryIndex,
    DocumentSummaryRetrieverMode,
)
from llama_index.core.indices.document_summary.retrievers import (
    DocumentSummaryIndexEmbeddingRetriever,
    DocumentSummaryIndexLLMRetriever,
    _filter_nodes,
)
from llama_index.core.response_synthesizers import get_response_synthesizer
from llama_index.core.schema import NodeRelationship, RelatedNodeInfo, TextNode
from llama_index.core.vector_stores.types import (
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
)
from tests.mock_utils.mock_prompts import MOCK_REFINE_PROMPT, MOCK_TEXT_QA_PROMPT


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


def test_llm_retriever(
    index: DocumentSummaryIndex,
) -> None:
    retriever = index.as_retriever(retriever_mode=DocumentSummaryRetrieverMode.LLM)
    assert isinstance(retriever, DocumentSummaryIndexLLMRetriever)
    results = retriever.retrieve("Test query")
    assert len(results) == 1


def _tenant_node(text: str, doc_id: str, tenant: str) -> TextNode:
    return TextNode(
        text=text,
        metadata={"tenant": tenant},
        relationships={NodeRelationship.SOURCE: RelatedNodeInfo(node_id=doc_id)},
    )


def _choose_all(answer: str, num_choices: int) -> Tuple[List[int], List[float]]:
    return list(range(1, num_choices + 1)), [1.0] * num_choices


@pytest.fixture()
def tenant_index(patch_llm_predictor, mock_embed_model) -> DocumentSummaryIndex:
    nodes = [
        _tenant_node("This is a test.", "doc_a", "A"),
        _tenant_node("Hello world.", "doc_b", "B"),
        _tenant_node("This is another test.", "doc_mixed", "A"),
        _tenant_node("Hello again.", "doc_mixed", "B"),
    ]
    response_synthesizer = get_response_synthesizer(
        text_qa_template=MOCK_TEXT_QA_PROMPT,
        refine_template=MOCK_REFINE_PROMPT,
    )
    return DocumentSummaryIndex(
        nodes,
        response_synthesizer=response_synthesizer,
        summary_query="summary_query",
        embed_model=mock_embed_model,
    )


TENANT_A = MetadataFilters(filters=[MetadataFilter(key="tenant", value="A")])
TENANT_A_TEXTS = ["This is a test.", "This is another test."]


def test_embedding_retriever_filters(tenant_index: DocumentSummaryIndex) -> None:
    results = tenant_index.as_retriever(similarity_top_k=3).retrieve("Test query")
    assert {r.node.metadata["tenant"] for r in results} == {"A", "B"}

    retriever = tenant_index.as_retriever(similarity_top_k=3, filters=TENANT_A)
    results = retriever.retrieve("Test query")
    assert sorted(r.node.get_content() for r in results) == TENANT_A_TEXTS


def test_llm_retriever_filters(tenant_index: DocumentSummaryIndex) -> None:
    retriever = tenant_index.as_retriever(
        retriever_mode=DocumentSummaryRetrieverMode.LLM,
        choice_top_k=3,
        parse_choice_select_answer_fn=_choose_all,
    )
    results = retriever.retrieve("Test query")
    assert {r.node.metadata["tenant"] for r in results} == {"A", "B"}

    retriever = tenant_index.as_retriever(
        retriever_mode=DocumentSummaryRetrieverMode.LLM,
        choice_top_k=3,
        parse_choice_select_answer_fn=_choose_all,
        filters=TENANT_A,
    )
    results = retriever.retrieve("Test query")
    assert sorted(r.node.get_content() for r in results) == TENANT_A_TEXTS


def test_llm_retriever_nested_filters(tenant_index: DocumentSummaryIndex) -> None:
    filters = MetadataFilters(
        filters=[
            MetadataFilters(
                filters=[
                    MetadataFilter(key="tenant", value="A"),
                    MetadataFilter(key="tenant", value="C"),
                ],
                condition=FilterCondition.OR,
            )
        ]
    )
    retriever = tenant_index.as_retriever(
        retriever_mode=DocumentSummaryRetrieverMode.LLM,
        choice_top_k=3,
        parse_choice_select_answer_fn=_choose_all,
        filters=filters,
    )
    results = retriever.retrieve("Test query")
    assert sorted(r.node.get_content() for r in results) == TENANT_A_TEXTS


@pytest.mark.parametrize("retriever_mode", list(DocumentSummaryRetrieverMode))
def test_retriever_filters_on_doc_id(
    tenant_index: DocumentSummaryIndex, retriever_mode: DocumentSummaryRetrieverMode
) -> None:
    retriever = tenant_index.as_retriever(
        retriever_mode=retriever_mode,
        similarity_top_k=3,
        choice_top_k=3,
        parse_choice_select_answer_fn=_choose_all,
        filters=MetadataFilters(filters=[MetadataFilter(key="doc_id", value="doc_a")]),
    )
    results = retriever.retrieve("Test query")
    assert [r.node.get_content() for r in results] == ["This is a test."]


@pytest.mark.parametrize(
    ("condition", "expected"),
    [
        (FilterCondition.AND, ["a1"]),
        (FilterCondition.OR, ["a1", "a2", "b1"]),
        (FilterCondition.NOT, ["b2"]),
    ],
)
def test_filter_nodes_conditions(
    condition: FilterCondition, expected: List[str]
) -> None:
    nodes = [
        TextNode(id_="a1", metadata={"tenant": "A", "year": 2024}),
        TextNode(id_="a2", metadata={"tenant": "A", "year": 2020}),
        TextNode(id_="b1", metadata={"tenant": "B", "year": 2024}),
        TextNode(id_="b2", metadata={"tenant": "B", "year": 2020}),
    ]
    filters = MetadataFilters(
        filters=[
            MetadataFilter(key="tenant", value="A"),
            MetadataFilter(key="year", value=2023, operator=FilterOperator.GT),
        ],
        condition=condition,
    )
    assert [n.node_id for n in _filter_nodes(nodes, filters)] == expected
    assert _filter_nodes(nodes, None) == nodes

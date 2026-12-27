from typing import List

import pytest

from llama_index.core.node_parser import SentenceWindowNodeParser
from llama_index.core.postprocessor import MetadataReplacementPostProcessor
from llama_index.core.schema import BaseNode, Document, NodeWithScore, TextNode
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.core.vector_stores.types import (
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
)


def test_metadata_replacement() -> None:
    node = TextNode(
        text="This is a test 1.", metadata={"key": "This is a another test."}
    )

    nodes = [NodeWithScore(node=node, score=1.0)]

    postprocessor = MetadataReplacementPostProcessor(target_metadata_key="key")

    nodes = postprocessor.postprocess_nodes(nodes)

    assert len(nodes) == 1
    assert nodes[0].node.get_content() == "This is a another test."


def test_metadata_replacement_falls_back_when_target_value_is_none() -> None:
    """A key present with an explicit None means no replacement, so the content stands."""
    node = TextNode(text="This is a test 1.", metadata={"key": None})

    nodes = [NodeWithScore(node=node, score=1.0)]

    postprocessor = MetadataReplacementPostProcessor(target_metadata_key="key")

    nodes = postprocessor.postprocess_nodes(nodes)

    assert len(nodes) == 1
    assert nodes[0].node.get_content() == "This is a test 1."


def test_metadata_replacement_falls_back_when_target_key_is_absent() -> None:
    node = TextNode(text="This is a test 1.", metadata={"other": "unrelated"})

    nodes = [NodeWithScore(node=node, score=1.0)]

    postprocessor = MetadataReplacementPostProcessor(target_metadata_key="key")

    nodes = postprocessor.postprocess_nodes(nodes)

    assert len(nodes) == 1
    assert nodes[0].node.get_content() == "This is a test 1."


TENANT_A = MetadataFilters(filters=[MetadataFilter(key="tenant", value="A")])


def _sentence_nodes(tenants: List[str], window_size: int = 2) -> List[BaseNode]:
    """One document, one sentence per tenant label, tenant set per node after parsing."""
    words = {"A": "apple", "B": "banana", "C": "cherry"}
    text = " ".join(f"Line {i} is about {words[t]}." for i, t in enumerate(tenants))
    parser = SentenceWindowNodeParser.from_defaults(window_size=window_size)
    nodes = parser.get_nodes_from_documents([Document(text=text, id_="doc")])
    assert len(nodes) == len(tenants)
    for node, tenant in zip(nodes, tenants):
        node.metadata["tenant"] = tenant
    return nodes


def _docstore(nodes: List[BaseNode]) -> SimpleDocumentStore:
    docstore = SimpleDocumentStore()
    docstore.add_documents(nodes)
    return docstore


def _join(nodes: List[BaseNode], *indexes: int) -> str:
    return " ".join(nodes[i].metadata["original_text"] for i in indexes)


def _replace(node: BaseNode, **kwargs) -> str:
    postprocessor = MetadataReplacementPostProcessor(
        target_metadata_key="window", **kwargs
    )
    result = postprocessor.postprocess_nodes([NodeWithScore(node=node, score=1.0)])
    return result[0].node.get_content()


def test_filtered_window_matches_stored_window_when_all_pass() -> None:
    nodes = _sentence_nodes(["A"] * 6)
    docstore = _docstore(nodes)

    for node in nodes:
        stored = node.metadata["window"]
        rebuilt = _replace(
            node.model_copy(deep=True),
            filters=TENANT_A,
            docstore=docstore,
            window_size=2,
        )
        assert rebuilt == stored


def test_filtered_window_drops_neighbours_that_fail_the_filter() -> None:
    nodes = _sentence_nodes(["A", "B", "A", "A", "B", "A"])
    docstore = _docstore(nodes)

    # Without filters the stored window leaks tenant B.
    assert "banana" in _replace(nodes[2].model_copy(deep=True))

    window = _replace(nodes[2], filters=TENANT_A, docstore=docstore, window_size=2)

    # Stops at line 1 (doesn't jump over it to line 0) and at line 4.
    assert window == _join(nodes, 2, 3)


def test_filtered_window_keeps_the_matched_sentence() -> None:
    nodes = _sentence_nodes(["B", "A", "B"])
    docstore = _docstore(nodes)

    window = _replace(nodes[1], filters=TENANT_A, docstore=docstore, window_size=2)

    assert window == _join(nodes, 1)


def test_filtered_window_stops_at_missing_neighbour() -> None:
    nodes = _sentence_nodes(["A", "A", "A", "A", "A"])
    docstore = _docstore([n for i, n in enumerate(nodes) if i != 3])

    window = _replace(nodes[2], filters=TENANT_A, docstore=docstore, window_size=2)

    assert window == _join(nodes, 0, 1, 2)


def test_filtered_window_supports_other_operators() -> None:
    nodes = _sentence_nodes(["A", "B", "C", "A"], window_size=3)
    docstore = _docstore(nodes)
    filters = MetadataFilters(
        filters=[
            MetadataFilter(key="tenant", value=["A", "B"], operator=FilterOperator.IN)
        ]
    )

    window = _replace(nodes[0], filters=filters, docstore=docstore, window_size=3)

    assert window == _join(nodes, 0, 1)


def test_filtered_window_is_stable_across_calls() -> None:
    nodes = _sentence_nodes(["A", "A", "B"])
    docstore = _docstore(nodes)
    postprocessor = MetadataReplacementPostProcessor(
        target_metadata_key="window",
        filters=TENANT_A,
        docstore=docstore,
        window_size=2,
    )
    retrieved = [NodeWithScore(node=nodes[1], score=1.0)]

    first = postprocessor.postprocess_nodes(retrieved)[0].node.get_content()
    second = postprocessor.postprocess_nodes(retrieved)[0].node.get_content()

    assert first == second == _join(nodes, 0, 1)


def test_filters_without_target_key_keep_content() -> None:
    node = TextNode(text="plain node", metadata={"tenant": "A"})

    content = _replace(node, filters=TENANT_A, docstore=SimpleDocumentStore())

    assert content == "plain node"


def test_filters_require_docstore() -> None:
    with pytest.raises(ValueError, match="docstore"):
        MetadataReplacementPostProcessor(target_metadata_key="window", filters=TENANT_A)

"""Node postprocessor tests."""

from importlib.util import find_spec
from pathlib import Path
from typing import Any, Dict, Generator, List, Tuple, cast

import pytest
from llama_index.core.base.llms.types import CompletionResponse, LLMMetadata
from llama_index.core.llms.callbacks import llm_completion_callback
from llama_index.core.llms.custom import CustomLLM
from llama_index.core.postprocessor.node import (
    AutoPrevNextNodePostprocessor,
    KeywordNodePostprocessor,
    PrevNextNodePostprocessor,
)
from llama_index.core.postprocessor.node_recency import (
    EmbeddingRecencyPostprocessor,
    FixedRecencyPostprocessor,
    TimeWeightedPostprocessor,
)
from llama_index.core.schema import (
    MetadataMode,
    NodeRelationship,
    NodeWithScore,
    QueryBundle,
    RelatedNodeInfo,
    TextNode,
)
from llama_index.core.storage.docstore.simple_docstore import SimpleDocumentStore

spacy_installed = bool(find_spec("spacy"))


def test_forward_back_processor(tmp_path: Path) -> None:
    """Test forward-back processor."""
    nodes = [
        TextNode(text="Hello world.", id_="3"),
        TextNode(text="This is a test.", id_="2"),
        TextNode(text="This is another test.", id_="1"),
        TextNode(text="This is a test v2.", id_="4"),
        TextNode(text="This is a test v3.", id_="5"),
    ]
    nodes_with_scores = [NodeWithScore(node=node) for node in nodes]
    for i, node in enumerate(nodes):
        if i > 0:
            node.relationships.update(
                {
                    NodeRelationship.PREVIOUS: RelatedNodeInfo(
                        node_id=nodes[i - 1].node_id
                    )
                },
            )
        if i < len(nodes) - 1:
            node.relationships.update(
                {NodeRelationship.NEXT: RelatedNodeInfo(node_id=nodes[i + 1].node_id)},
            )

    docstore = SimpleDocumentStore()
    docstore.add_documents(nodes)

    # check for a single node
    node_postprocessor = PrevNextNodePostprocessor(
        docstore=docstore, num_nodes=2, mode="next"
    )
    processed_nodes = node_postprocessor.postprocess_nodes([nodes_with_scores[0]])
    assert len(processed_nodes) == 3
    assert processed_nodes[0].node.node_id == "3"
    assert processed_nodes[1].node.node_id == "2"
    assert processed_nodes[2].node.node_id == "1"

    # check for multiple nodes (nodes should not be duped)
    node_postprocessor = PrevNextNodePostprocessor(
        docstore=docstore, num_nodes=1, mode="next"
    )
    processed_nodes = node_postprocessor.postprocess_nodes(
        [
            nodes_with_scores[1],
            nodes_with_scores[2],
        ]
    )
    assert len(processed_nodes) == 3
    assert processed_nodes[0].node.node_id == "2"
    assert processed_nodes[1].node.node_id == "1"
    assert processed_nodes[2].node.node_id == "4"

    # check for previous
    node_postprocessor = PrevNextNodePostprocessor(
        docstore=docstore, num_nodes=1, mode="previous"
    )
    processed_nodes = node_postprocessor.postprocess_nodes(
        [
            nodes_with_scores[1],
            nodes_with_scores[2],
        ]
    )
    assert len(processed_nodes) == 3
    assert processed_nodes[0].node.node_id == "3"
    assert processed_nodes[1].node.node_id == "2"
    assert processed_nodes[2].node.node_id == "1"

    # check that both works
    node_postprocessor = PrevNextNodePostprocessor(
        docstore=docstore, num_nodes=1, mode="both"
    )
    processed_nodes = node_postprocessor.postprocess_nodes([nodes_with_scores[2]])
    assert len(processed_nodes) == 3
    # nodes are sorted
    assert processed_nodes[0].node.node_id == "2"
    assert processed_nodes[1].node.node_id == "1"
    assert processed_nodes[2].node.node_id == "4"

    # check that num_nodes too high still works
    node_postprocessor = PrevNextNodePostprocessor(
        docstore=docstore, num_nodes=4, mode="both"
    )
    processed_nodes = node_postprocessor.postprocess_nodes([nodes_with_scores[2]])
    assert len(processed_nodes) == 5
    # nodes are sorted
    assert processed_nodes[0].node.node_id == "3"
    assert processed_nodes[1].node.node_id == "2"
    assert processed_nodes[2].node.node_id == "1"
    assert processed_nodes[3].node.node_id == "4"
    assert processed_nodes[4].node.node_id == "5"

    # check that nodes with gaps works
    node_postprocessor = PrevNextNodePostprocessor(
        docstore=docstore, num_nodes=1, mode="both"
    )
    processed_nodes = node_postprocessor.postprocess_nodes(
        [
            nodes_with_scores[0],
            nodes_with_scores[4],
        ]
    )
    assert len(processed_nodes) == 4
    # nodes are sorted
    assert processed_nodes[0].node.node_id == "3"
    assert processed_nodes[1].node.node_id == "2"
    assert processed_nodes[2].node.node_id == "4"
    assert processed_nodes[3].node.node_id == "5"

    # check that nodes with gaps works
    node_postprocessor = PrevNextNodePostprocessor(
        docstore=docstore, num_nodes=0, mode="both"
    )
    processed_nodes = node_postprocessor.postprocess_nodes(
        [
            nodes_with_scores[0],
            nodes_with_scores[4],
        ]
    )
    assert len(processed_nodes) == 2
    # nodes are sorted
    assert processed_nodes[0].node.node_id == "3"
    assert processed_nodes[1].node.node_id == "5"

    # check that raises value error for invalid mode
    with pytest.raises(ValueError):
        PrevNextNodePostprocessor(docstore=docstore, num_nodes=4, mode="asdfasdf")


class _FixedAnswerLLM(CustomLLM):
    """LLM that always answers with the same string."""

    answer: str = "NEXT"

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(context_window=4096, num_output=16, model_name="fixed")

    @llm_completion_callback()
    def complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponse:
        return CompletionResponse(text=self.answer)

    @llm_completion_callback()
    def stream_complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> Generator[CompletionResponse, None, None]:
        yield CompletionResponse(text=self.answer, delta=self.answer)


def _linked_docstore(
    node_ids: List[str],
) -> Tuple[List[TextNode], SimpleDocumentStore]:
    """Build a chain of nodes whose ids do not sort in chain order."""
    nodes = [TextNode(text=f"Section {i}", id_=nid) for i, nid in enumerate(node_ids)]
    for i, node in enumerate(nodes):
        if i > 0:
            node.relationships[NodeRelationship.PREVIOUS] = RelatedNodeInfo(
                node_id=nodes[i - 1].node_id
            )
        if i < len(nodes) - 1:
            node.relationships[NodeRelationship.NEXT] = RelatedNodeInfo(
                node_id=nodes[i + 1].node_id
            )
    docstore = SimpleDocumentStore()
    docstore.add_documents(nodes)
    return nodes, docstore


@pytest.mark.parametrize(
    ("answer", "retrieved", "expected"),
    [
        ("NEXT", [1], ["Section 1", "Section 2", "Section 3"]),
        ("PREVIOUS", [3], ["Section 1", "Section 2", "Section 3"]),
    ],
)
def test_auto_prev_next_keeps_reading_order(
    answer: str, retrieved: List[int], expected: List[str]
) -> None:
    """Expanded nodes follow prev/next order, not node id order."""
    nodes, docstore = _linked_docstore(["d", "c", "b", "a"])
    postprocessor = AutoPrevNextNodePostprocessor(
        docstore=docstore, llm=_FixedAnswerLLM(answer=answer), num_nodes=2
    )
    processed = postprocessor.postprocess_nodes(
        [NodeWithScore(node=nodes[i], score=0.9) for i in retrieved],
        query_bundle=QueryBundle("what comes next?"),
    )
    assert [n.node.text for n in processed] == expected


def test_auto_prev_next_keeps_unrelated_nodes_in_retrieval_order() -> None:
    """Nodes that are not neighbours keep the order they were retrieved in."""
    nodes, docstore = _linked_docstore(["d", "c", "b", "a"])
    postprocessor = AutoPrevNextNodePostprocessor(
        docstore=docstore, llm=_FixedAnswerLLM(answer="NONE"), num_nodes=1
    )
    processed = postprocessor.postprocess_nodes(
        [
            NodeWithScore(node=nodes[0], score=0.9),
            NodeWithScore(node=nodes[3], score=0.8),
        ],
        query_bundle=QueryBundle("what is this?"),
    )
    assert [n.node.text for n in processed] == ["Section 0", "Section 3"]


@pytest.mark.parametrize(
    ("answer", "retrieved", "expected"),
    [
        ("NEXT", [3, 0], [0, 1, 2, 3, 4]),
        ("PREVIOUS", [1, 4], [0, 1, 2, 3, 4]),
    ],
)
def test_auto_prev_next_joins_adjacent_windows(
    answer: str, retrieved: List[int], expected: List[int]
) -> None:
    """Windows from several hits are joined into one chain in source order."""
    nodes, docstore = _linked_docstore(["e", "d", "c", "b", "a"])
    postprocessor = AutoPrevNextNodePostprocessor(
        docstore=docstore, llm=_FixedAnswerLLM(answer=answer), num_nodes=2
    )
    hits = [
        NodeWithScore(node=nodes[i], score=1.0 - 0.1 * k)
        for k, i in enumerate(retrieved)
    ]
    processed = postprocessor.postprocess_nodes(hits, query_bundle=QueryBundle("q"))
    assert [n.node.text for n in processed] == [f"Section {i}" for i in expected]


def test_auto_prev_next_terminates_on_cyclic_links() -> None:
    """A cycle in the prev/next links does not loop or drop nodes."""
    nodes, docstore = _linked_docstore(["c", "b", "a"])
    nodes[0].relationships[NodeRelationship.PREVIOUS] = RelatedNodeInfo(
        node_id=nodes[2].node_id
    )
    nodes[2].relationships[NodeRelationship.NEXT] = RelatedNodeInfo(
        node_id=nodes[0].node_id
    )
    docstore.add_documents(nodes)
    postprocessor = AutoPrevNextNodePostprocessor(
        docstore=docstore, llm=_FixedAnswerLLM(answer="NONE"), num_nodes=1
    )
    processed = postprocessor.postprocess_nodes(
        [NodeWithScore(node=n, score=1.0) for n in nodes],
        query_bundle=QueryBundle("q"),
    )
    texts = [n.node.text for n in processed]
    assert len(texts) == 3
    assert sorted(texts) == [f"Section {i}" for i in range(3)]


def test_auto_prev_next_never_drops_nodes_on_forked_links() -> None:
    """Forked links (two nodes claiming the same predecessor) lose nothing."""
    nodes = [TextNode(text=t, id_=i) for t, i in (("A", "a"), ("B", "b"), ("C", "c"))]
    nodes[0].relationships[NodeRelationship.NEXT] = RelatedNodeInfo(node_id="b")
    nodes[1].relationships[NodeRelationship.PREVIOUS] = RelatedNodeInfo(node_id="a")
    nodes[2].relationships[NodeRelationship.PREVIOUS] = RelatedNodeInfo(node_id="a")
    docstore = SimpleDocumentStore()
    docstore.add_documents(nodes)
    postprocessor = AutoPrevNextNodePostprocessor(
        docstore=docstore, llm=_FixedAnswerLLM(answer="NONE"), num_nodes=1
    )
    processed = postprocessor.postprocess_nodes(
        [NodeWithScore(node=n, score=1.0) for n in nodes],
        query_bundle=QueryBundle("q"),
    )
    assert sorted(n.node.text for n in processed) == ["A", "B", "C"]


def test_auto_prev_next_ignores_list_valued_relationships() -> None:
    """A list-valued PREVIOUS relationship must not raise for answer NONE."""
    node = TextNode(text="A", id_="a")
    node.relationships[NodeRelationship.PREVIOUS] = [  # type: ignore[assignment]
        RelatedNodeInfo(node_id="x")
    ]
    postprocessor = AutoPrevNextNodePostprocessor(
        docstore=SimpleDocumentStore(),
        llm=_FixedAnswerLLM(answer="NONE"),
        num_nodes=1,
    )
    processed = postprocessor.postprocess_nodes(
        [NodeWithScore(node=node, score=1.0)], query_bundle=QueryBundle("q")
    )
    assert [n.node.text for n in processed] == ["A"]


def test_fixed_recency_postprocessor() -> None:
    """Test fixed recency processor."""
    # try in metadata
    nodes = [
        TextNode(
            text="Hello world.",
            id_="1",
            metadata={"date": "2020-01-01"},
            excluded_embed_metadata_keys=["date"],
        ),
        TextNode(
            text="This is a test.",
            id_="2",
            metadata={"date": "2020-01-02"},
            excluded_embed_metadata_keys=["date"],
        ),
        TextNode(
            text="This is another test.",
            id_="3",
            metadata={"date": "2020-01-03"},
            excluded_embed_metadata_keys=["date"],
        ),
        TextNode(
            text="This is a test v2.",
            id_="4",
            metadata={"date": "2020-01-04"},
            excluded_embed_metadata_keys=["date"],
        ),
    ]
    node_with_scores = [NodeWithScore(node=node) for node in nodes]

    postprocessor = FixedRecencyPostprocessor(top_k=1)
    query_bundle: QueryBundle = QueryBundle(query_str="What is?")
    result_nodes = postprocessor.postprocess_nodes(
        node_with_scores, query_bundle=query_bundle
    )
    assert len(result_nodes) == 1
    assert (
        result_nodes[0].node.get_content(metadata_mode=MetadataMode.ALL)
        == "date: 2020-01-04\n\nThis is a test v2."
    )


def test_embedding_recency_postprocessor() -> None:
    """Test fixed recency processor."""
    # try in node info
    nodes = [
        TextNode(
            text="Hello world.",
            id_="1",
            metadata={"date": "2020-01-01"},
            excluded_embed_metadata_keys=["date"],
        ),
        TextNode(
            text="This is a test.",
            id_="2",
            metadata={"date": "2020-01-02"},
            excluded_embed_metadata_keys=["date"],
        ),
        TextNode(
            text="This is another test.",
            id_="3",
            metadata={"date": "2020-01-02"},
            excluded_embed_metadata_keys=["date"],
        ),
        TextNode(
            text="This is another test.",
            id_="3v2",
            metadata={"date": "2020-01-03"},
            excluded_embed_metadata_keys=["date"],
        ),
        TextNode(
            text="This is a test v2.",
            id_="4",
            metadata={"date": "2020-01-04"},
            excluded_embed_metadata_keys=["date"],
        ),
    ]
    nodes_with_scores = [NodeWithScore(node=node) for node in nodes]

    postprocessor = EmbeddingRecencyPostprocessor(
        top_k=1,
        in_metadata=False,
        query_embedding_tmpl="{context_str}",
    )
    query_bundle: QueryBundle = QueryBundle(query_str="What is?")
    result_nodes = postprocessor.postprocess_nodes(
        nodes_with_scores, query_bundle=query_bundle
    )
    # TODO: bring back this test
    # assert len(result_nodes) == 4
    assert result_nodes[0].node.get_content() == "This is a test v2."
    assert cast(Dict, result_nodes[0].node.metadata)["date"] == "2020-01-04"
    # assert result_nodes[1].node.get_content() == "This is another test."
    # assert result_nodes[1].node.node_id == "3v2"
    # assert cast(Dict, result_nodes[1].node.metadata)["date"] == "2020-01-03"
    # assert result_nodes[2].node.get_content() == "This is a test."
    # assert cast(Dict, result_nodes[2].node.metadata)["date"] == "2020-01-02"


def test_time_weighted_postprocessor() -> None:
    """Test time weighted processor."""
    key = "__last_accessed__"
    # try in metadata
    nodes = [
        TextNode(text="Hello world.", id_="1", metadata={key: 0}),
        TextNode(text="This is a test.", id_="2", metadata={key: 1}),
        TextNode(text="This is another test.", id_="3", metadata={key: 2}),
        TextNode(text="This is a test v2.", id_="4", metadata={key: 3}),
    ]
    node_with_scores = [NodeWithScore(node=node) for node in nodes]

    # high time decay
    postprocessor = TimeWeightedPostprocessor(
        top_k=1, time_decay=0.99999, time_access_refresh=True, now=4.0
    )
    result_nodes_with_score = postprocessor.postprocess_nodes(node_with_scores)

    assert len(result_nodes_with_score) == 1
    assert result_nodes_with_score[0].node.get_content() == "This is a test v2."
    assert cast(Dict, nodes[0].metadata)[key] == 0
    assert cast(Dict, nodes[3].metadata)[key] != 3

    # low time decay
    # artificially make earlier nodes more relevant
    # therefore postprocessor should still rank earlier nodes higher
    nodes = [
        TextNode(text="Hello world.", id_="1", metadata={key: 0}),
        TextNode(text="This is a test.", id_="2", metadata={key: 1}),
        TextNode(text="This is another test.", id_="3", metadata={key: 2}),
        TextNode(text="This is a test v2.", id_="4", metadata={key: 3}),
    ]
    node_with_scores = [
        NodeWithScore(node=node, score=-float(idx)) for idx, node in enumerate(nodes)
    ]
    postprocessor = TimeWeightedPostprocessor(
        top_k=1, time_decay=0.000000000002, time_access_refresh=True, now=4.0
    )
    result_nodes_with_score = postprocessor.postprocess_nodes(node_with_scores)
    assert len(result_nodes_with_score) == 1
    assert result_nodes_with_score[0].node.get_content() == "Hello world."
    assert cast(Dict, nodes[0].metadata)[key] != 0
    assert cast(Dict, nodes[3].metadata)[key] == 3


@pytest.mark.skipif(not spacy_installed, reason="spacy not installed")
def test_keyword_postprocessor() -> None:
    """Test keyword processor."""
    key = "__last_accessed__"
    # try in metadata
    nodes = [
        TextNode(text="Hello world.", id_="1", metadata={key: 0}),
        TextNode(text="This is a test.", id_="2", metadata={key: 1}),
        TextNode(text="This is another test.", id_="3", metadata={key: 2}),
        TextNode(text="This is a test v2.", id_="4", metadata={key: 3}),
    ]
    node_with_scores = [NodeWithScore(node=node) for node in nodes]

    postprocessor = KeywordNodePostprocessor(required_keywords=["This"])
    new_nodes = postprocessor.postprocess_nodes(node_with_scores)
    assert new_nodes[0].node.get_content() == "This is a test."
    assert new_nodes[1].node.get_content() == "This is another test."
    assert new_nodes[2].node.get_content() == "This is a test v2."

    postprocessor = KeywordNodePostprocessor(required_keywords=["Hello"])
    new_nodes = postprocessor.postprocess_nodes(node_with_scores)
    assert new_nodes[0].node.get_content() == "Hello world."
    assert len(new_nodes) == 1

    postprocessor = KeywordNodePostprocessor(required_keywords=["is another"])
    new_nodes = postprocessor.postprocess_nodes(node_with_scores)
    assert new_nodes[0].node.get_content() == "This is another test."
    assert len(new_nodes) == 1

    # test exclude keywords
    postprocessor = KeywordNodePostprocessor(exclude_keywords=["is another"])
    new_nodes = postprocessor.postprocess_nodes(node_with_scores)
    assert new_nodes[1].node.get_content() == "This is a test."
    assert new_nodes[2].node.get_content() == "This is a test v2."
    assert len(new_nodes) == 3


@pytest.mark.skipif(not spacy_installed, reason="spacy not installed")
def test_keyword_postprocessor_for_non_english() -> None:
    """Test keyword processor for non English."""
    try:
        key = "__last_accessed__"
        # try in metadata
        nodes = [
            TextNode(text="こんにちは世界。", id_="1", metadata={key: 0}),
            TextNode(text="これはテストです。", id_="2", metadata={key: 1}),
            TextNode(text="これは別のテストです。", id_="3", metadata={key: 2}),
            TextNode(text="これはテストv2です。", id_="4", metadata={key: 3}),
        ]
        node_with_scores = [NodeWithScore(node=node) for node in nodes]

        postprocessor = KeywordNodePostprocessor(required_keywords=["これ"], lang="ja")
        new_nodes = postprocessor.postprocess_nodes(node_with_scores)
        assert new_nodes[0].node.get_content() == "これはテストです。"
        assert new_nodes[1].node.get_content() == "これは別のテストです。"
        assert new_nodes[2].node.get_content() == "これはテストv2です。"

        postprocessor = KeywordNodePostprocessor(required_keywords=["別の"], lang="ja")
        new_nodes = postprocessor.postprocess_nodes(node_with_scores)
        assert new_nodes[0].node.get_content() == "これは別のテストです。"
        assert len(new_nodes) == 1

        # test exclude keywords
        postprocessor = KeywordNodePostprocessor(exclude_keywords=["別の"], lang="ja")
        new_nodes = postprocessor.postprocess_nodes(node_with_scores)
        assert new_nodes[1].node.get_content() == "これはテストです。"
        assert new_nodes[2].node.get_content() == "これはテストv2です。"
        assert len(new_nodes) == 3

        # test both required and exclude keywords
        postprocessor = KeywordNodePostprocessor(
            required_keywords=["テスト"], exclude_keywords=["v2"], lang="ja"
        )
        new_nodes = postprocessor.postprocess_nodes(node_with_scores)
        assert new_nodes[0].node.get_content() == "これはテストです。"
        assert new_nodes[1].node.get_content() == "これは別のテストです。"
        assert len(new_nodes) == 2
    except ImportError:
        pass

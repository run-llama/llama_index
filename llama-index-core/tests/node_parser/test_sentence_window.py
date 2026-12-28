import json
from typing import Dict, List, Optional

import pytest

from llama_index.core import MockEmbedding, VectorStoreIndex
from llama_index.core.node_parser.text.sentence_window import (
    SentenceWindowNodeParser,
    window_node_ids_metadata_key,
)
from llama_index.core.postprocessor import MetadataReplacementPostProcessor
from llama_index.core.schema import BaseNode, Document

CANARY = "CNRY-DELETED-B0"
_SENTENCES = [
    "A0 public",
    f"B0 {CANARY}",
    "A1 public",
    "C0 far",
]
_IDS_KEY = window_node_ids_metadata_key("window")


def test_split_and_window() -> None:
    document = Document(text="This is a test 1. This is a test 2. This is a test 3.")

    node_parser = SentenceWindowNodeParser.from_defaults()

    nodes = node_parser.get_nodes_from_documents([document])

    assert len(nodes) == 3
    assert nodes[0].get_content() == "This is a test 1. "
    assert nodes[1].get_content() == "This is a test 2. "
    assert nodes[2].get_content() == "This is a test 3."

    assert (
        nodes[0].metadata["window"]
        == "This is a test 1.  This is a test 2.  This is a test 3."
    )
    assert nodes[0].metadata["original_text"] == "This is a test 1. "


def _split_lines(text: str) -> List[str]:
    return [line for line in text.split("\n") if line]


def _sentence_id(index: int, _doc: Document) -> str:
    return f"s{index}"


def _window_nodes(window_size: int = 2) -> List[BaseNode]:
    parser = SentenceWindowNodeParser.from_defaults(
        sentence_splitter=_split_lines,
        window_size=window_size,
        id_func=_sentence_id,
    )
    document = Document(text="\n".join(_SENTENCES))
    return parser.get_nodes_from_documents([document])


def _index(nodes: Optional[List[BaseNode]] = None) -> VectorStoreIndex:
    return VectorStoreIndex(
        nodes if nodes is not None else _window_nodes(),
        embed_model=MockEmbedding(embed_dim=8),
    )


def _windows(index: VectorStoreIndex) -> Dict[str, str]:
    return {
        node_id: node.metadata["window"]
        for node_id, node in index.docstore.docs.items()
    }


def _window_ids(index: VectorStoreIndex, node_id: str) -> List[str]:
    raw = index.docstore.get_node(node_id).metadata[_IDS_KEY]
    parsed = json.loads(raw)
    assert isinstance(parsed, list)
    return parsed


def test_sentence_window_records_source_node_ids() -> None:
    nodes = _window_nodes(window_size=1)

    assert json.loads(nodes[0].metadata[_IDS_KEY]) == ["s0", "s1"]
    assert json.loads(nodes[1].metadata[_IDS_KEY]) == ["s0", "s1", "s2"]
    assert nodes[0].metadata["window"] == f"A0 public B0 {CANARY}"
    assert _IDS_KEY in nodes[0].excluded_embed_metadata_keys
    assert _IDS_KEY in nodes[0].excluded_llm_metadata_keys


def test_delete_nodes_removes_sentence_from_sibling_windows() -> None:
    """Deleting a sentence drops it from siblings, including across the gap."""
    index = _index()

    index.delete_nodes(["s1"], delete_from_docstore=True)

    assert "s1" not in index.docstore.docs
    windows = _windows(index)
    assert windows["s0"] == "A0 public A1 public"
    assert windows["s2"] == "A0 public A1 public C0 far"
    assert windows["s3"] == "A1 public C0 far"
    assert _window_ids(index, "s2") == ["s0", "s2", "s3"]
    assert all(CANARY not in window for window in windows.values())

    replaced = MetadataReplacementPostProcessor(
        target_metadata_key="window"
    ).postprocess_nodes(index.as_retriever(similarity_top_k=10).retrieve("public"))
    rendered = {node.node_id: node.text for node in replaced}
    assert rendered["s0"] == "A0 public A1 public"
    assert rendered["s2"] == "A0 public A1 public C0 far"
    assert CANARY not in "\n".join(rendered.values())


def test_node_text_update_replaces_sentence_in_sibling_windows() -> None:
    """Re-inserting a node with new text rewrites windows that quote it."""
    index = _index()
    node = index.docstore.get_node("s1")
    node.set_content("B0 revised")

    index.insert_nodes([node])

    windows = _windows(index)
    assert windows["s0"] == "A0 public B0 revised A1 public"
    assert windows["s1"] == "A0 public B0 revised A1 public C0 far"
    assert windows["s2"] == "A0 public B0 revised A1 public C0 far"
    assert windows["s3"] == "B0 revised A1 public C0 far"
    assert all(CANARY not in window for window in windows.values())

    replaced = MetadataReplacementPostProcessor(
        target_metadata_key="window"
    ).postprocess_nodes(index.as_retriever(similarity_top_k=10).retrieve("public"))
    assert all(CANARY not in node.text for node in replaced)
    assert "B0 revised" in "\n".join(node.text for node in replaced)


def test_deleted_sentence_is_not_restored_by_a_later_update() -> None:
    index = _index()
    index.delete_nodes(["s1"], delete_from_docstore=False)
    survivor = index.docstore.get_node("s2")
    survivor.set_content("A1 revised")

    index.insert_nodes([survivor])

    windows = _windows(index)
    assert windows["s0"] == "A0 public A1 revised"
    assert windows["s2"] == "A0 public A1 revised C0 far"
    assert windows["s3"] == "A1 revised C0 far"
    assert "s1" not in _window_ids(index, "s0")
    assert all(CANARY not in windows[node_id] for node_id in ("s0", "s2", "s3"))


@pytest.mark.asyncio
async def test_async_delete_and_update_refresh_sentence_windows() -> None:
    deleted = _index()
    await deleted.adelete_nodes(["s1"], delete_from_docstore=True)
    assert _windows(deleted)["s2"] == "A0 public A1 public C0 far"
    assert CANARY not in "\n".join(_windows(deleted).values())

    updated = _index()
    node = updated.docstore.get_node("s1")
    node.set_content("B0 revised")
    await updated.ainsert_nodes([node])
    assert _windows(updated)["s0"] == "A0 public B0 revised A1 public"
    assert CANARY not in _windows(updated)["s3"]

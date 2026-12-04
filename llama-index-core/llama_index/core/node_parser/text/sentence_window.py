"""Simple node parser."""

import json
from typing import Any, Callable, Dict, List, Optional, Sequence, Set

from llama_index.core.bridge.pydantic import Field
from llama_index.core.callbacks.base import CallbackManager
from llama_index.core.node_parser.interface import NodeParser
from llama_index.core.node_parser.node_utils import (
    build_nodes_from_splits,
    default_id_func,
)
from llama_index.core.node_parser.text.utils import split_by_sentence_tokenizer
from llama_index.core.schema import BaseNode, Document, MetadataMode
from llama_index.core.storage.docstore.types import BaseDocumentStore
from llama_index.core.utils import get_tqdm_iterable

DEFAULT_WINDOW_SIZE = 3
DEFAULT_WINDOW_METADATA_KEY = "window"
DEFAULT_OG_TEXT_METADATA_KEY = "original_text"
# Suffix appended to the window metadata key. The value is a JSON list of the
# node ids that produced the window, stored as a string so flat metadata stores
# (which reject lists) can persist it.
WINDOW_NODE_IDS_SUFFIX = "_node_ids"


def window_node_ids_metadata_key(window_metadata_key: str) -> str:
    """
    Metadata key that records which nodes a sentence window was built from.
    """
    return f"{window_metadata_key}{WINDOW_NODE_IDS_SUFFIX}"


def _sentence_text(node: BaseNode) -> str:
    """Return the node's own sentence, without metadata."""
    return node.get_content(metadata_mode=MetadataMode.NONE)


def _parse_window_node_ids(value: Any) -> Optional[List[str]]:
    """Parse a stored window node-id list. Invalid values are ignored."""
    raw = value
    if isinstance(value, str):
        try:
            raw = json.loads(value)
        except json.JSONDecodeError:
            return None
    if not isinstance(raw, list):
        return None
    node_ids: List[str] = []
    for item in raw:
        if not isinstance(item, str):
            return None
        node_ids.append(item)
    return node_ids


def _sentence_window_groups(node: BaseNode) -> List[tuple[str, str, List[str]]]:
    """
    Return ``(window_key, ids_key, node_ids)`` for each sentence window on ``node``.
    """
    groups: List[tuple[str, str, List[str]]] = []
    for key, value in node.metadata.items():
        if not isinstance(key, str) or not key.endswith(WINDOW_NODE_IDS_SUFFIX):
            continue
        window_key = key[: -len(WINDOW_NODE_IDS_SUFFIX)]
        if window_key == "" or window_key not in node.metadata:
            continue
        node_ids = _parse_window_node_ids(value)
        if node_ids is None:
            continue
        groups.append((window_key, key, node_ids))
    return groups


def _sentence_window_node_ids(node: BaseNode) -> List[str]:
    """Node ids recorded on ``node``'s sentence windows, in first-seen order."""
    ordered: List[str] = []
    seen: Set[str] = set()
    for _, _, node_ids in _sentence_window_groups(node):
        for node_id in node_ids:
            if node_id in seen:
                continue
            seen.add(node_id)
            ordered.append(node_id)
    return ordered


class SentenceWindowNodeParser(NodeParser):
    """
    Sentence window node parser.

    Splits a document into Nodes, with each node being a sentence.
    Each node contains a window from the surrounding sentences in the metadata.
    The window also records the ids of those sentences so it can be rebuilt when
    one of them is deleted or its text changes.

    Args:
        sentence_splitter (Optional[Callable]): splits text into sentences
        include_metadata (bool): whether to include metadata in nodes
        include_prev_next_rel (bool): whether to include prev/next relationships

    """

    sentence_splitter: Callable[[str], List[str]] = Field(
        default_factory=split_by_sentence_tokenizer,
        description="The text splitter to use when splitting documents.",
        exclude=True,
    )
    window_size: int = Field(
        default=DEFAULT_WINDOW_SIZE,
        description="The number of sentences on each side of a sentence to capture.",
        gt=0,
    )
    window_metadata_key: str = Field(
        default=DEFAULT_WINDOW_METADATA_KEY,
        description="The metadata key to store the sentence window under.",
    )
    original_text_metadata_key: str = Field(
        default=DEFAULT_OG_TEXT_METADATA_KEY,
        description="The metadata key to store the original sentence in.",
    )

    @classmethod
    def class_name(cls) -> str:
        return "SentenceWindowNodeParser"

    @classmethod
    def from_defaults(
        cls,
        sentence_splitter: Optional[Callable[[str], List[str]]] = None,
        window_size: int = DEFAULT_WINDOW_SIZE,
        window_metadata_key: str = DEFAULT_WINDOW_METADATA_KEY,
        original_text_metadata_key: str = DEFAULT_OG_TEXT_METADATA_KEY,
        include_metadata: bool = True,
        include_prev_next_rel: bool = True,
        callback_manager: Optional[CallbackManager] = None,
        id_func: Optional[Callable[[int, Document], str]] = None,
    ) -> "SentenceWindowNodeParser":
        callback_manager = callback_manager or CallbackManager([])

        sentence_splitter = sentence_splitter or split_by_sentence_tokenizer()

        id_func = id_func or default_id_func

        return cls(
            sentence_splitter=sentence_splitter,
            window_size=window_size,
            window_metadata_key=window_metadata_key,
            original_text_metadata_key=original_text_metadata_key,
            include_metadata=include_metadata,
            include_prev_next_rel=include_prev_next_rel,
            callback_manager=callback_manager,
            id_func=id_func,
        )

    def _parse_nodes(
        self,
        nodes: Sequence[BaseNode],
        show_progress: bool = False,
        **kwargs: Any,
    ) -> List[BaseNode]:
        """Parse document into nodes."""
        all_nodes: List[BaseNode] = []
        nodes_with_progress = get_tqdm_iterable(nodes, show_progress, "Parsing nodes")

        for node in nodes_with_progress:
            nodes = self.build_window_nodes_from_documents([node])
            all_nodes.extend(nodes)

        return all_nodes

    def build_window_nodes_from_documents(
        self, documents: Sequence[Document]
    ) -> List[BaseNode]:
        """Build window nodes from documents."""
        all_nodes: List[BaseNode] = []
        for doc in documents:
            text = doc.text
            text_splits = self.sentence_splitter(text)
            nodes = build_nodes_from_splits(
                text_splits,
                doc,
                id_func=self.id_func,
            )

            # add window to each node
            ids_key = window_node_ids_metadata_key(self.window_metadata_key)
            for i, node in enumerate(nodes):
                window_nodes = nodes[
                    max(0, i - self.window_size) : min(
                        i + self.window_size + 1, len(nodes)
                    )
                ]

                node.metadata[self.window_metadata_key] = " ".join(
                    [_sentence_text(n) for n in window_nodes]
                )
                node.metadata[self.original_text_metadata_key] = _sentence_text(node)
                # JSON string, not a list: some vector stores only accept flat metadata.
                node.metadata[ids_key] = json.dumps([n.node_id for n in window_nodes])

                # exclude window metadata from embed and llm
                excluded_keys = [
                    self.window_metadata_key,
                    self.original_text_metadata_key,
                    ids_key,
                ]
                node.excluded_embed_metadata_keys.extend(excluded_keys)
                node.excluded_llm_metadata_keys.extend(excluded_keys)

            all_nodes.extend(nodes)

        return all_nodes


def _refresh_sentence_window_metadata(
    nodes: Sequence[BaseNode],
    *,
    removed_node_ids: Optional[Sequence[str]] = None,
    updated_node_ids: Optional[Sequence[str]] = None,
) -> List[BaseNode]:
    """
    Rebuild sentence-window metadata from the current text of ``nodes``.

    A window is rewritten only when it cites a removed or updated node and every
    cited id is either loaded here or removed. Removed ids are dropped. Updated
    ids contribute their current sentence. Nodes whose metadata changed are
    returned.
    """
    removed: Set[str] = set(removed_node_ids or ())
    updated: Set[str] = set(updated_node_ids or ())
    if not removed and not updated:
        return []

    by_id = {node.node_id: node for node in nodes}
    changed: List[BaseNode] = []
    for node in nodes:
        if node.node_id in removed:
            continue
        node_changed = False
        for window_key, ids_key, window_ids in _sentence_window_groups(node):
            cited = set(window_ids)
            if cited.isdisjoint(removed) and cited.isdisjoint(updated):
                continue
            if any(
                node_id not in by_id and node_id not in removed
                for node_id in window_ids
            ):
                # Missing sentences are not the ones being removed. Leave the
                # frozen window rather than dropping text we could not reload.
                continue
            new_ids = [node_id for node_id in window_ids if node_id not in removed]
            new_window = " ".join(_sentence_text(by_id[node_id]) for node_id in new_ids)
            new_ids_value = json.dumps(new_ids)
            if (
                node.metadata.get(window_key) != new_window
                or node.metadata.get(ids_key) != new_ids_value
            ):
                node.metadata[window_key] = new_window
                node.metadata[ids_key] = new_ids_value
                node_changed = True
        if node_changed:
            changed.append(node)
    return changed


def _changed_window_updates(
    updates: Sequence[BaseNode],
    existing_by_id: Dict[str, BaseNode],
) -> List[BaseNode]:
    """Updates whose sentence text differs from the stored node."""
    changed: List[BaseNode] = []
    for node in updates:
        if not _sentence_window_node_ids(node):
            continue
        existing = existing_by_id.get(node.node_id)
        if existing is None:
            continue
        if _sentence_text(existing) == _sentence_text(node):
            continue
        changed.append(node)
    return changed


def _related_window_node_ids(
    removed_nodes: Sequence[BaseNode],
    changed_updates: Sequence[BaseNode],
    existing_by_id: Dict[str, BaseNode],
) -> Set[str]:
    """
    Ids of nodes whose windows must be reconsidered.

    Parser windows are symmetric: if A's window includes B, B's window includes
    A. The ids recorded on the removed or updated node are the siblings that
    still quote it.
    """
    related: Set[str] = set()
    for node in removed_nodes:
        related.update(_sentence_window_node_ids(node))
    for node in changed_updates:
        related.update(_sentence_window_node_ids(node))
        existing = existing_by_id.get(node.node_id)
        if existing is not None:
            related.update(_sentence_window_node_ids(existing))
    return related


def _windows_to_persist(
    loaded_nodes: Sequence[BaseNode],
    updated_nodes: Sequence[BaseNode],
    *,
    removed_node_ids: Sequence[str],
    changed_updates: Sequence[BaseNode],
) -> List[BaseNode]:
    """
    Rewrite windows in memory.

    Nodes in ``updated_nodes`` are mutated in place and left for the caller to
    store. Other changed nodes are returned so the caller can write them.
    """
    update_by_id = {node.node_id: node for node in updated_nodes}
    by_id: Dict[str, BaseNode] = {}
    for node in loaded_nodes:
        by_id[node.node_id] = update_by_id.get(node.node_id, node)
    for node in changed_updates:
        by_id[node.node_id] = node

    changed = _refresh_sentence_window_metadata(
        list(by_id.values()),
        removed_node_ids=removed_node_ids,
        updated_node_ids=[node.node_id for node in changed_updates],
    )
    skip = set(update_by_id) | set(removed_node_ids)
    return [node for node in changed if node.node_id not in skip]


def _sentence_window_refresh_plan(
    removed_nodes: Sequence[BaseNode],
    updates: Sequence[BaseNode],
    existing_by_id: Dict[str, BaseNode],
) -> Optional[tuple[List[BaseNode], Set[str]]]:
    """Return changed updates and the ids to reload, or None when nothing changed."""
    changed_updates = _changed_window_updates(updates, existing_by_id)
    if not removed_nodes and not changed_updates:
        return None
    related_ids = _related_window_node_ids(
        removed_nodes, changed_updates, existing_by_id
    )
    if not related_ids:
        return None
    return changed_updates, related_ids


def refresh_docstore_sentence_windows(
    docstore: BaseDocumentStore,
    *,
    removed_node_ids: Optional[Sequence[str]] = None,
    updated_nodes: Optional[Sequence[BaseNode]] = None,
) -> None:
    """
    Rebuild sentence windows in ``docstore`` after a delete or a node text update.

    ``updated_nodes`` are about to be written by the caller. Their window
    metadata is updated in place and they are not written here. Sibling nodes
    whose windows changed are written back to the docstore.

    Nodes that do not record sentence-window ids are left unchanged. Vector
    stores that keep their own copy of node text, and do not read it back from
    this docstore, are not updated.
    """
    removed_ids = list(removed_node_ids or [])
    updates = list(updated_nodes or [])
    if (
        updates
        and not removed_ids
        and not any(_sentence_window_node_ids(node) for node in updates)
    ):
        return

    removed_nodes: List[BaseNode] = []
    if removed_ids:
        removed_nodes = [
            node
            for node in docstore.get_nodes(removed_ids, raise_error=False)
            if _sentence_window_node_ids(node)
        ]

    existing_by_id: Dict[str, BaseNode] = {}
    for node in updates:
        if not _sentence_window_node_ids(node):
            continue
        existing = docstore.get_node(node.node_id, raise_error=False)
        if existing is None:
            continue
        existing_by_id[node.node_id] = existing

    plan = _sentence_window_refresh_plan(removed_nodes, updates, existing_by_id)
    if plan is None:
        return
    changed_updates, related_ids = plan
    to_save = _windows_to_persist(
        docstore.get_nodes(list(related_ids), raise_error=False),
        updates,
        removed_node_ids=removed_ids,
        changed_updates=changed_updates,
    )
    if to_save:
        docstore.add_documents(to_save, allow_update=True)


async def arefresh_docstore_sentence_windows(
    docstore: BaseDocumentStore,
    *,
    removed_node_ids: Optional[Sequence[str]] = None,
    updated_nodes: Optional[Sequence[BaseNode]] = None,
) -> None:
    """Async version of :func:`refresh_docstore_sentence_windows`."""
    removed_ids = list(removed_node_ids or [])
    updates = list(updated_nodes or [])
    if (
        updates
        and not removed_ids
        and not any(_sentence_window_node_ids(node) for node in updates)
    ):
        return

    removed_nodes: List[BaseNode] = []
    if removed_ids:
        loaded_removed = await docstore.aget_nodes(removed_ids, raise_error=False)
        removed_nodes = [
            node for node in loaded_removed if _sentence_window_node_ids(node)
        ]

    existing_by_id: Dict[str, BaseNode] = {}
    for node in updates:
        if not _sentence_window_node_ids(node):
            continue
        existing = await docstore.aget_node(node.node_id, raise_error=False)
        if existing is None:
            continue
        existing_by_id[node.node_id] = existing

    plan = _sentence_window_refresh_plan(removed_nodes, updates, existing_by_id)
    if plan is None:
        return
    changed_updates, related_ids = plan
    loaded = await docstore.aget_nodes(list(related_ids), raise_error=False)
    to_save = _windows_to_persist(
        loaded,
        updates,
        removed_node_ids=removed_ids,
        changed_updates=changed_updates,
    )
    if to_save:
        await docstore.async_add_documents(to_save, allow_update=True)

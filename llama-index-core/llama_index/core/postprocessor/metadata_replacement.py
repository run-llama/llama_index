from typing import Any, Dict, List, Optional

from llama_index.core.bridge.pydantic import ConfigDict, Field
from llama_index.core.node_parser.text.sentence_window import DEFAULT_WINDOW_SIZE
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import (
    BaseNode,
    MetadataMode,
    NodeRelationship,
    NodeWithScore,
    QueryBundle,
)
from llama_index.core.storage.docstore import BaseDocumentStore
from llama_index.core.vector_stores.types import MetadataFilters
from llama_index.core.vector_stores.utils import build_metadata_filter_fn


class MetadataReplacementPostProcessor(BaseNodePostprocessor):
    """
    Replace each node's content with the value of a metadata key.

    Used with `SentenceWindowNodeParser` to swap a matched sentence for its
    window. The window text is stored when the document is parsed, so it can
    include neighbouring sentences that the retriever's metadata filters
    would exclude. Pass the same `filters` and the `docstore` holding the
    sentence nodes to rebuild the window at query time from the neighbours
    that pass the filters instead.

    Args:
        target_metadata_key (str): Metadata key to replace node content with.
        filters (Optional[MetadataFilters]): Filters every neighbouring
            sentence in the window has to pass. Requires `docstore`.
        docstore (Optional[BaseDocumentStore]): Document store with the
            sentence nodes, used to walk PREVIOUS/NEXT relationships.
        window_size (int): Sentences to include on each side when rebuilding
            the window. Should match the parser's `window_size`.

    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    target_metadata_key: str = Field(
        description="Target metadata key to replace node content with."
    )
    filters: Optional[MetadataFilters] = Field(
        default=None,
        description="Filters the sentences in a rebuilt window have to pass.",
    )
    docstore: Optional[BaseDocumentStore] = Field(
        default=None,
        description="Document store with the sentence nodes.",
        exclude=True,
    )
    window_size: int = Field(
        default=DEFAULT_WINDOW_SIZE,
        description="Sentences on each side of a rebuilt window.",
        gt=0,
    )

    def __init__(
        self,
        target_metadata_key: str,
        filters: Optional[MetadataFilters] = None,
        docstore: Optional[BaseDocumentStore] = None,
        window_size: int = DEFAULT_WINDOW_SIZE,
        **kwargs: Any,
    ) -> None:
        if filters is not None and docstore is None:
            raise ValueError(
                "`docstore` is required when `filters` is set, so the window can "
                "be rebuilt from the sentences that pass the filters."
            )
        super().__init__(
            target_metadata_key=target_metadata_key,
            filters=filters,
            docstore=docstore,
            window_size=window_size,
            **kwargs,
        )

    @classmethod
    def class_name(cls) -> str:
        return "MetadataReplacementPostProcessor"

    def _postprocess_nodes(
        self,
        nodes: List[NodeWithScore],
        query_bundle: Optional[QueryBundle] = None,
    ) -> List[NodeWithScore]:
        for n in nodes:
            replacement = n.node.metadata.get(self.target_metadata_key)
            if replacement is None:
                replacement = n.node.get_content(metadata_mode=MetadataMode.NONE)
            elif self.filters is not None:
                replacement = self._filtered_window(n.node)
            n.node.set_content(replacement)

        return nodes

    def _filtered_window(self, node: BaseNode) -> str:
        assert self.docstore is not None
        docstore = self.docstore
        # Read the sentence from the docstore: the retrieved node may already
        # hold a window from an earlier call.
        center = docstore.get_node(node.node_id, raise_error=False) or node
        fetched: Dict[str, BaseNode] = {}
        passes = build_metadata_filter_fn(
            lambda node_id: fetched[node_id].metadata, self.filters
        )

        def walk(relationship: NodeRelationship) -> List[str]:
            texts: List[str] = []
            current = center
            for _ in range(self.window_size):
                related = current.relationships.get(relationship)
                if related is None or isinstance(related, list):
                    break
                neighbour = docstore.get_node(related.node_id, raise_error=False)
                # Stop at the first missing or filtered-out sentence, so the
                # window never joins sentences that weren't next to each other.
                if neighbour is None:
                    break
                fetched[neighbour.node_id] = neighbour
                if not passes(neighbour.node_id):
                    break
                texts.append(_text(neighbour))
                current = neighbour
            return texts

        before = walk(NodeRelationship.PREVIOUS)
        after = walk(NodeRelationship.NEXT)
        return " ".join([*reversed(before), _text(center), *after])


def _text(node: BaseNode) -> str:
    return node.get_content(metadata_mode=MetadataMode.NONE)

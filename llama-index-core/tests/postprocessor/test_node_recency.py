from typing import List

from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.postprocessor import EmbeddingRecencyPostprocessor
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode


class MarkerEmbedding(BaseEmbedding):
    def _vec(self, text: str) -> List[float]:
        return [1.0, 0.0] if "alpha" in text else [0.0, 1.0]

    def _get_query_embedding(self, query: str) -> List[float]:
        return self._vec(query)

    async def _aget_query_embedding(self, query: str) -> List[float]:
        return self._vec(query)

    def _get_text_embedding(self, text: str) -> List[float]:
        return self._vec(text)


def _node(node_id: str, text: str, date: str) -> NodeWithScore:
    return NodeWithScore(
        node=TextNode(id_=node_id, text=text, metadata={"date": date}),
        score=1.0,
    )


def test_embedding_recency_input_order_differs_from_date_order() -> None:
    # Input order is not date order: embeddings must be compared against
    # the node at the same date-sorted position, not the input position.
    nodes = [
        _node("old-alpha", "alpha", "2024-01-01"),
        _node("new-alpha", "alpha", "2024-03-01"),
        _node("mid-beta", "beta", "2024-02-01"),
    ]
    processor = EmbeddingRecencyPostprocessor(
        embed_model=MarkerEmbedding(), similarity_cutoff=0.7
    )
    result = processor.postprocess_nodes(nodes, query_bundle=QueryBundle("q"))
    assert [n.node.node_id for n in result] == ["new-alpha", "mid-beta"]

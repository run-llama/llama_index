from typing import List, Optional

import pytest

from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.embeddings.mock_embed_model import MockEmbedding
from llama_index.core.indices.query.query_transform.base import IdentityQueryTransform
from llama_index.core.indices.vector_store import VectorStoreIndex
from llama_index.core.retrievers.recursive_retriever import RecursiveRetriever
from llama_index.core.retrievers.transform_retriever import TransformRetriever
from llama_index.core.schema import (
    IndexNode,
    NodeRelationship,
    NodeWithScore,
    QueryBundle,
    RelatedNodeInfo,
    TextNode,
)
from llama_index.core.vector_stores.types import (
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
)


class _StaticRetriever(BaseRetriever):
    """Test retriever returning fixed nodes and exposing an optional filters attribute."""

    def __init__(
        self,
        nodes: List[NodeWithScore],
        filters: Optional[MetadataFilters] = None,
        *,
        public_attr: bool = False,
    ) -> None:
        self._nodes = nodes
        if public_attr:
            self.filters = filters
        else:
            self._filters = filters
        super().__init__()

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        return list(self._nodes)


def test_recursive_retriever_filters_node_dict_with_vector_retriever() -> None:
    """Reproduces #24630: root VectorIndexRetriever metadata filters must apply to node_dict."""
    embed_model = MockEmbedding(embed_dim=4)
    index_node_a = IndexNode(
        text="summary for tenant A",
        index_id="leaf_a",
        metadata={"tenant": "A"},
    )
    index_node_cross = IndexNode(
        text="appendix pointer for tenant A",
        index_id="leaf_b",
        metadata={"tenant": "A"},
    )
    leaf_a = TextNode(
        id_="leaf_a",
        text="public tenant A details",
        metadata={"tenant": "A"},
    )
    leaf_b = TextNode(
        id_="leaf_b",
        text="appendix SECRET CNRY-B details",
        metadata={"tenant": "B"},
    )

    index = VectorStoreIndex(
        nodes=[index_node_a, index_node_cross],
        embed_model=embed_model,
    )
    filters = MetadataFilters(
        filters=[MetadataFilter(key="tenant", value="A", operator=FilterOperator.EQ)]
    )
    root_retriever = index.as_retriever(similarity_top_k=5, filters=filters)
    recursive = RecursiveRetriever(
        root_id="root",
        retriever_dict={"root": root_retriever},
        node_dict={"leaf_a": leaf_a, "leaf_b": leaf_b},
    )

    results = recursive.retrieve("appendix details")
    assert [r.node.node_id for r in results] == ["leaf_a"]
    assert all(r.node.metadata.get("tenant") == "A" for r in results)
    assert all("CNRY-B" not in r.node.get_content() for r in results)

    all_results, additional = recursive.retrieve_all(QueryBundle("appendix details"))
    assert [r.node.node_id for r in all_results] == ["leaf_a"]
    assert additional == []


@pytest.mark.asyncio
async def test_recursive_retriever_aretrieve_filters_node_dict() -> None:
    """Async aretrieve must enforce metadata filters on node_dict leaves."""
    leaf_a = TextNode(id_="leaf_a", text="allowed", metadata={"tenant": "A"})
    leaf_b = TextNode(id_="leaf_b", text="secret", metadata={"tenant": "B"})
    root = _StaticRetriever(
        nodes=[
            NodeWithScore(node=IndexNode(text="p1", index_id="leaf_a"), score=0.9),
            NodeWithScore(node=IndexNode(text="p2", index_id="leaf_b"), score=0.8),
        ],
        filters=MetadataFilters(filters=[MetadataFilter(key="tenant", value="A")]),
    )
    recursive = RecursiveRetriever(
        root_id="root",
        retriever_dict={"root": root},
        node_dict={"leaf_a": leaf_a, "leaf_b": leaf_b},
    )

    results = await recursive.aretrieve("query")
    assert len(results) == 1
    assert results[0].node.node_id == "leaf_a"
    assert results[0].score == pytest.approx(0.9)


def test_recursive_retriever_propagates_root_and_sub_retriever_filters() -> None:
    """Both root and sub-retriever filters must be satisfied by dereferenced node_dict leaves."""
    leaf_ok = TextNode(
        id_="leaf_ok",
        text="tenant A US",
        metadata={"tenant": "A", "region": "us"},
    )
    leaf_wrong_region = TextNode(
        id_="leaf_eu",
        text="tenant A EU",
        metadata={"tenant": "A", "region": "eu"},
    )
    leaf_wrong_tenant = TextNode(
        id_="leaf_b",
        text="tenant B US",
        metadata={"tenant": "B", "region": "us"},
    )

    root = _StaticRetriever(
        nodes=[
            NodeWithScore(node=IndexNode(text="to sub", index_id="sub"), score=0.95)
        ],
        filters=MetadataFilters(filters=[MetadataFilter(key="tenant", value="A")]),
    )
    sub = _StaticRetriever(
        nodes=[
            NodeWithScore(node=IndexNode(text="ok", index_id="leaf_ok"), score=0.9),
            NodeWithScore(node=IndexNode(text="eu", index_id="leaf_eu"), score=0.8),
            NodeWithScore(node=IndexNode(text="b", index_id="leaf_b"), score=0.7),
        ],
        filters=MetadataFilters(filters=[MetadataFilter(key="region", value="us")]),
    )

    recursive = RecursiveRetriever(
        root_id="root",
        retriever_dict={"root": root, "sub": sub},
        node_dict={
            "leaf_ok": leaf_ok,
            "leaf_eu": leaf_wrong_region,
            "leaf_b": leaf_wrong_tenant,
        },
    )

    results = recursive.retrieve("query")
    assert [r.node.node_id for r in results] == ["leaf_ok"]


def test_recursive_retriever_propagates_root_filter_through_unfiltered_sub_retriever() -> (
    None
):
    """An unfiltered sub-retriever must not drop the root retriever's metadata filter."""
    leaf_a = TextNode(id_="leaf_a", text="allowed", metadata={"tenant": "A"})
    leaf_b = TextNode(id_="leaf_b", text="denied", metadata={"tenant": "B"})

    root = _StaticRetriever(
        nodes=[NodeWithScore(node=IndexNode(text="sub", index_id="sub"), score=1.0)],
        filters=MetadataFilters(filters=[MetadataFilter(key="tenant", value="A")]),
    )
    sub = _StaticRetriever(
        nodes=[
            NodeWithScore(node=IndexNode(text="a", index_id="leaf_a"), score=0.9),
            NodeWithScore(node=IndexNode(text="b", index_id="leaf_b"), score=0.8),
        ],
        filters=None,
    )

    recursive = RecursiveRetriever(
        root_id="root",
        retriever_dict={"root": root, "sub": sub},
        node_dict={"leaf_a": leaf_a, "leaf_b": leaf_b},
    )

    results = recursive.retrieve("query")
    assert [r.node.node_id for r in results] == ["leaf_a"]


def test_recursive_retriever_supports_nested_metadata_filters() -> None:
    """Nested MetadataFilters (AND / OR / NOT) must be evaluated accurately on node_dict leaves."""
    leaf_match_1 = TextNode(
        id_="m1", text="a", metadata={"tenant": "A", "level": 3, "status": "active"}
    )
    leaf_match_2 = TextNode(
        id_="m2",
        text="b",
        metadata={"tenant": "A", "role": "admin", "status": "active"},
    )
    leaf_excluded_not = TextNode(
        id_="x1", text="c", metadata={"tenant": "A", "level": 5, "status": "archived"}
    )
    leaf_excluded_or = TextNode(
        id_="x2", text="d", metadata={"tenant": "A", "level": 1, "role": "guest"}
    )

    nested_filters = MetadataFilters(
        condition=FilterCondition.AND,
        filters=[
            MetadataFilter(key="tenant", value="A", operator=FilterOperator.EQ),
            MetadataFilters(
                condition=FilterCondition.OR,
                filters=[
                    MetadataFilter(key="level", value=3, operator=FilterOperator.GTE),
                    MetadataFilter(
                        key="role", value="admin", operator=FilterOperator.EQ
                    ),
                ],
            ),
            MetadataFilters(
                condition=FilterCondition.NOT,
                filters=[
                    MetadataFilter(
                        key="status", value="archived", operator=FilterOperator.EQ
                    )
                ],
            ),
        ],
    )

    root = _StaticRetriever(
        nodes=[
            NodeWithScore(node=IndexNode(text=n.id_, index_id=n.id_), score=0.5)
            for n in (leaf_match_1, leaf_match_2, leaf_excluded_not, leaf_excluded_or)
        ],
        filters=nested_filters,
    )
    recursive = RecursiveRetriever(
        root_id="root",
        retriever_dict={"root": root},
        node_dict={
            n.id_: n
            for n in (leaf_match_1, leaf_match_2, leaf_excluded_not, leaf_excluded_or)
        },
    )

    results = recursive.retrieve("query")
    assert [r.node.node_id for r in results] == ["m1", "m2"]


def test_recursive_retriever_unfiltered_preserves_existing_behavior() -> None:
    """When no MetadataFilters are configured, all node_dict leaves are returned."""
    leaf_a = TextNode(id_="leaf_a", text="A", metadata={"tenant": "A"})
    leaf_b = TextNode(id_="leaf_b", text="B", metadata={"tenant": "B"})
    root = _StaticRetriever(
        nodes=[
            NodeWithScore(node=IndexNode(text="a", index_id="leaf_a"), score=0.9),
            NodeWithScore(node=IndexNode(text="b", index_id="leaf_b"), score=0.8),
        ],
        filters=None,
    )
    recursive = RecursiveRetriever(
        root_id="root",
        retriever_dict={"root": root},
        node_dict={"leaf_a": leaf_a, "leaf_b": leaf_b},
    )

    results = recursive.retrieve("query")
    assert [r.node.node_id for r in results] == ["leaf_a", "leaf_b"]


def test_recursive_retriever_supports_wrapped_and_public_filter_retrievers() -> None:
    """Filters on wrapped retrievers (e.g. TransformRetriever) and public `.filters` are honored."""
    leaf_a = TextNode(
        id_="leaf_a",
        text="A",
        metadata={"tenant": "A"},
        relationships={NodeRelationship.SOURCE: RelatedNodeInfo(node_id="doc_a")},
    )
    leaf_b = TextNode(
        id_="leaf_b",
        text="B",
        metadata={"tenant": "B"},
        relationships={NodeRelationship.SOURCE: RelatedNodeInfo(node_id="doc_b")},
    )
    inner = _StaticRetriever(
        nodes=[
            NodeWithScore(node=IndexNode(text="a", index_id="leaf_a"), score=0.9),
            NodeWithScore(node=IndexNode(text="b", index_id="leaf_b"), score=0.8),
        ],
        filters=MetadataFilters(filters=[MetadataFilter(key="doc_id", value="doc_a")]),
        public_attr=True,
    )
    wrapped = TransformRetriever(inner, IdentityQueryTransform())
    recursive = RecursiveRetriever(
        root_id="root",
        retriever_dict={"root": wrapped},
        node_dict={"leaf_a": leaf_a, "leaf_b": leaf_b},
    )

    results = recursive.retrieve("query")
    assert [r.node.node_id for r in results] == ["leaf_a"]

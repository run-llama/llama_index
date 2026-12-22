"""Source attribution of property-graph triplets retrieved by BasePGRetriever."""

from llama_index.core.graph_stores.types import (
    TRIPLET_SOURCE_KEY,
    EntityNode,
    Relation,
    Triplet,
)
from llama_index.core.indices.property_graph.sub_retrievers.base import BasePGRetriever
from llama_index.core.schema import NodeRelationship


class _ConcreteRetriever(BasePGRetriever):
    def retrieve_from_graph(self, query_bundle):  # pragma: no cover - not used
        raise NotImplementedError

    async def aretrieve_from_graph(self, query_bundle):  # pragma: no cover - not used
        raise NotImplementedError


def _retriever() -> BasePGRetriever:
    return _ConcreteRetriever(graph_store=None)


def _shared_library_triplets() -> list[Triplet]:
    """Two documents stating facts about the same subject entity."""
    library = EntityNode(
        label="organization",
        name="Harbor Library",
        properties={TRIPLET_SOURCE_KEY: "chess-notice"},
    )
    poetry = EntityNode(label="event", name="poetry readings")
    chess = EntityNode(label="event", name="chess evenings")
    return [
        (
            library,
            Relation(
                label="hosts",
                source_id=library.id,
                target_id=poetry.id,
                properties={TRIPLET_SOURCE_KEY: "poetry-notice"},
            ),
            poetry,
        ),
        (
            library,
            Relation(
                label="hosts",
                source_id=library.id,
                target_id=chess.id,
                properties={TRIPLET_SOURCE_KEY: "chess-notice"},
            ),
            chess,
        ),
    ]


def test_relation_source_wins_over_shared_entity_source():
    """The relation's source document wins over the shared entity's (#24605)."""
    nodes = _retriever()._get_nodes_with_score(_shared_library_triplets())

    assert [
        node.node.relationships[NodeRelationship.SOURCE].node_id for node in nodes
    ] == ["poetry-notice", "chess-notice"]


def test_falls_back_to_entity_source_when_relation_has_none():
    library = EntityNode(
        label="organization",
        name="Harbor Library",
        properties={TRIPLET_SOURCE_KEY: "library-notice"},
    )
    book_fair = EntityNode(label="event", name="book fair")
    triplet: Triplet = (
        library,
        Relation(label="hosts", source_id=library.id, target_id=book_fair.id),
        book_fair,
    )

    nodes = _retriever()._get_nodes_with_score([triplet])

    assert (
        nodes[0].node.relationships[NodeRelationship.SOURCE].node_id == "library-notice"
    )


def test_omits_source_when_relation_and_entity_have_none():
    library = EntityNode(label="organization", name="Harbor Library")
    book_fair = EntityNode(label="event", name="book fair")
    triplet: Triplet = (
        library,
        Relation(label="hosts", source_id=library.id, target_id=book_fair.id),
        book_fair,
    )

    nodes = _retriever()._get_nodes_with_score([triplet])

    assert NodeRelationship.SOURCE not in nodes[0].node.relationships


def test_empty_relation_source_falls_back_to_entity_source():
    """An empty-string relation source id is no source at all: fall back."""
    library = EntityNode(label="organization", name="Harbor Library")
    book_fair = EntityNode(label="event", name="book fair")
    relation = Relation(label="hosts", source_id=library.id, target_id=book_fair.id)
    relation.properties[TRIPLET_SOURCE_KEY] = ""
    library.properties[TRIPLET_SOURCE_KEY] = "poetry-notice"
    triplet: Triplet = (library, relation, book_fair)

    nodes = _retriever()._get_nodes_with_score([triplet])

    assert nodes[0].node.relationships[NodeRelationship.SOURCE].node_id == "poetry-notice"


def test_no_source_when_relation_and_entity_have_empty_source():
    library = EntityNode(label="organization", name="Harbor Library")
    book_fair = EntityNode(label="event", name="book fair")
    relation = Relation(label="hosts", source_id=library.id, target_id=book_fair.id)
    relation.properties[TRIPLET_SOURCE_KEY] = ""
    library.properties[TRIPLET_SOURCE_KEY] = ""
    triplet: Triplet = (library, relation, book_fair)

    nodes = _retriever()._get_nodes_with_score([triplet])

    assert NodeRelationship.SOURCE not in nodes[0].node.relationships

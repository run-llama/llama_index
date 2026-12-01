from typing import Any, List

from llama_index.core import MockEmbedding, PropertyGraphIndex
from llama_index.core.graph_stores.simple_labelled import SimplePropertyGraphStore
from llama_index.core.graph_stores.types import (
    KG_NODES_KEY,
    KG_RELATIONS_KEY,
    EntityNode,
    Relation,
    Triplet,
)
from llama_index.core.indices.property_graph.sub_retrievers.base import BasePGRetriever
from llama_index.core.llms.mock import MockLLM
from llama_index.core.schema import (
    BaseNode,
    NodeRelationship,
    NodeWithScore,
    QueryBundle,
    TextNode,
    TransformComponent,
)
from llama_index.core.vector_stores.simple import SimpleVectorStore


class SharedEntityExtractor(TransformComponent):
    """Each source node asserts one fact about the same subject entity."""

    def __call__(self, nodes: List[BaseNode], **kwargs: Any) -> List[BaseNode]:
        out: List[BaseNode] = []
        for node in nodes:
            event = node.get_content()
            subject = EntityNode(name="Harbor Library", label="PLACE")
            obj = EntityNode(name=event, label="EVENT")
            relation = Relation(label="HOSTS", source_id=subject.id, target_id=obj.id)
            out.append(
                TextNode(
                    id_=node.node_id,
                    text=node.get_content(),
                    metadata={
                        KG_NODES_KEY: [subject, obj],
                        KG_RELATIONS_KEY: [relation],
                    },
                )
            )
        return out


class AllTripletsRetriever(BasePGRetriever):
    def retrieve_from_graph(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        triplets: List[Triplet] = self._graph_store.get_triplets(
            entity_names=["Harbor Library"]
        )
        return self._get_nodes_with_score(triplets)

    async def aretrieve_from_graph(
        self, query_bundle: QueryBundle
    ) -> List[NodeWithScore]:
        return self.retrieve_from_graph(query_bundle)


def _build_store() -> SimplePropertyGraphStore:
    graph_store = SimplePropertyGraphStore()
    PropertyGraphIndex(
        nodes=[
            TextNode(id_="poetry-notice", text="poetry readings"),
            TextNode(id_="chess-notice", text="chess evenings"),
        ],
        property_graph_store=graph_store,
        vector_store=SimpleVectorStore(),
        llm=MockLLM(),
        embed_model=MockEmbedding(embed_dim=8),
        kg_extractors=[SharedEntityExtractor()],
        embed_kg_nodes=False,
    )
    return graph_store


def test_shared_entity_facts_keep_their_own_source_document() -> None:
    retriever = AllTripletsRetriever(_build_store(), include_text=False)
    nodes = retriever.retrieve("Harbor Library")

    source_by_fact = {}
    for n in nodes:
        source = n.node.relationships[NodeRelationship.SOURCE].node_id
        source_by_fact[n.node.get_content()] = source

    assert len(source_by_fact) == 2
    for fact, source in source_by_fact.items():
        expected = "poetry-notice" if "poetry" in fact else "chess-notice"
        assert source == expected, f"{fact!r} attributed to {source!r}"


def test_source_falls_back_to_subject_when_relation_has_none() -> None:
    subject = EntityNode(name="A", properties={"triplet_source_id": "doc-a"})
    obj = EntityNode(name="B")
    relation = Relation(label="REL", source_id="A", target_id="B")
    retriever = AllTripletsRetriever(SimplePropertyGraphStore(), include_text=False)

    [result] = retriever._get_nodes_with_score([(subject, relation, obj)])

    assert result.node.relationships[NodeRelationship.SOURCE].node_id == "doc-a"

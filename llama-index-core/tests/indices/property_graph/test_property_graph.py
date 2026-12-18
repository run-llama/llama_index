from unittest.mock import MagicMock
from typing import Any, List

import pytest

from llama_index.core import PropertyGraphIndex, Document, MockEmbedding
from llama_index.core.graph_stores.simple_labelled import SimplePropertyGraphStore
from llama_index.core.graph_stores.types import (
    EntityNode,
    Relation,
    KG_NODES_KEY,
    KG_RELATIONS_KEY,
)
from llama_index.core.indices.property_graph import LLMSynonymRetriever
from llama_index.core.llms.mock import MockLLM
from llama_index.core.schema import BaseNode, TextNode, TransformComponent
from llama_index.core.vector_stores.simple import SimpleVectorStore


class MockKGExtractor(TransformComponent):
    """A mock knowledge graph extractor that extracts a simple relation from a text."""

    def __call__(self, nodes: List[BaseNode], **kwargs: Any) -> List[BaseNode]:
        entity1 = EntityNode(name="Logan", label="PERSON")
        entity2 = EntityNode(name="Canada", label="LOCATION")
        relation = Relation(label="BORN_IN", source_id=entity1.id, target_id=entity2.id)

        return [
            TextNode(
                id_="test",
                text="Logan was born in Canada",
                metadata={
                    KG_NODES_KEY: [entity1, entity2],
                    KG_RELATIONS_KEY: [relation],
                },
            ),
        ]


def test_construction() -> None:
    graph_store = SimplePropertyGraphStore()
    vector_store = SimpleVectorStore()
    kg_extractor = MockKGExtractor()

    # test construction
    index = PropertyGraphIndex.from_documents(
        [Document.example()],
        property_graph_store=graph_store,
        vector_store=vector_store,
        llm=MockLLM(),
        embed_model=MockEmbedding(embed_dim=256),
        kg_extractors=[kg_extractor],
    )

    embeddings = vector_store.get("Logan")
    assert len(embeddings) == 256

    embeddings = vector_store.get("Canada")
    assert len(embeddings) == 256

    kg_nodes = graph_store.get(ids=["Logan", "Canada"])
    assert kg_nodes is not None
    assert len(kg_nodes) == 2
    assert kg_nodes[0].embedding is None
    assert kg_nodes[0].embedding is None

    # test inserting a duplicate node (should not insert)
    index._insert_nodes_to_vector_index = MagicMock()
    index.insert_nodes(kg_extractor([]))

    assert index._insert_nodes_to_vector_index.call_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    ("use_custom_parser", "expected_fact"),
    [
        (True, "SKU-42 -> STOCKED_AT -> East warehouse"),
        (False, "Sku-42 -> STOCKED_AT -> West warehouse"),
    ],
    ids=["custom-parser", "default-parser"],
)
async def test_synonym_retriever_respects_custom_entity_ids(
    use_async: bool, use_custom_parser: bool, expected_fact: str
) -> None:
    graph_store = SimplePropertyGraphStore()
    graph_store.upsert_relations(
        [
            Relation(
                label="STOCKED_AT", source_id="SKU-42", target_id="East warehouse"
            ),
            Relation(
                label="STOCKED_AT", source_id="Sku-42", target_id="West warehouse"
            ),
        ]
    )
    retriever = LLMSynonymRetriever(
        graph_store=graph_store,
        llm=MockLLM(),
        synonym_prompt="{query_str}",
        output_parsing_fn=str.split if use_custom_parser else None,
        include_text=False,
    )

    results = (
        await retriever.aretrieve("SKU-42")
        if use_async
        else retriever.retrieve("SKU-42")
    )

    assert [item.text for item in results] == [expected_fact]

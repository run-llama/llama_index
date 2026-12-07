from unittest.mock import MagicMock

from llama_index.core.bridge.pydantic import BaseModel
from llama_index.core.callbacks import CallbackManager
from llama_index.core.graph_stores.types import PropertyGraphStore
from llama_index.core.indices.property_graph.sub_retrievers.cypher_template import (
    CypherTemplateRetriever,
)
from llama_index.core.llms.mock import MockLLM


class Params(BaseModel):
    name: str


def test_cypher_template_preserves_callback_manager() -> None:
    store = MagicMock(spec=PropertyGraphStore)
    store.supports_structured_queries = True
    manager = CallbackManager()
    retriever = CypherTemplateRetriever(
        store,
        Params,
        "RETURN $name",
        llm=MockLLM(),
        callback_manager=manager,
    )

    assert retriever.callback_manager is manager
    assert retriever.include_text is False
    assert retriever.include_properties is False

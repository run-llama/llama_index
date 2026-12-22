import pytest
import logging
from typing import Any
from llama_index.core.graph_stores.types import KG_RELATIONS_KEY
from unittest.mock import MagicMock
from llama_index.core.schema import TextNode
from llama_index.core.llms.mock import MockLLM
from llama_index.core.indices.property_graph.transformations.simple_llm import (
    SimpleLLMPathExtractor,
)
from llama_index.core.indices.property_graph.transformations.schema_llm import (
    SchemaLLMPathExtractor,
)
from llama_index.core.indices.property_graph.transformations.dynamic_llm import (
    DynamicLLMPathExtractor,
)


class FailingMockLLM(MockLLM):
    """Mock LLM that simulates an API error during prediction."""

    @property
    def metadata(self):
        return MagicMock()

    async def apredict(self, *args, **kwargs):
        raise ValueError("Simulated LLM apredict error")

    async def astructured_predict(self, *args, **kwargs):
        raise ValueError("Simulated LLM astructured_predict error")


@pytest.mark.asyncio
async def test_simple_llm_extractor_error_handling(caplog):
    node = TextNode(text="Test node")

    # Test graceful degradation (default)
    extractor = SimpleLLMPathExtractor(llm=FailingMockLLM(), raise_on_error=False)
    with caplog.at_level(logging.ERROR):
        result_nodes = await extractor.acall([node])

    assert len(result_nodes) == 1
    assert "Error during extraction: Simulated LLM apredict error" in caplog.text

    # Test strict raise
    extractor_strict = SimpleLLMPathExtractor(llm=FailingMockLLM(), raise_on_error=True)
    with pytest.raises(ValueError, match="Simulated LLM apredict error"):
        await extractor_strict.acall([node])


@pytest.mark.asyncio
async def test_schema_llm_extractor_error_handling(caplog):
    node = TextNode(text="Test node")

    # Test graceful degradation (default)
    extractor = SchemaLLMPathExtractor(llm=FailingMockLLM(), raise_on_error=False)
    with caplog.at_level(logging.ERROR):
        result_nodes = await extractor.acall([node])

    assert len(result_nodes) == 1
    assert (
        "Error during extraction: Simulated LLM astructured_predict error"
        in caplog.text
    )

    # Test strict raise
    extractor_strict = SchemaLLMPathExtractor(llm=FailingMockLLM(), raise_on_error=True)
    with pytest.raises(ValueError, match="Simulated LLM astructured_predict error"):
        await extractor_strict.acall([node])


@pytest.mark.asyncio
async def test_dynamic_llm_extractor_error_handling(caplog):
    node = TextNode(text="Test node")

    # Test graceful degradation (default)
    extractor = DynamicLLMPathExtractor(llm=FailingMockLLM(), raise_on_error=False)
    with caplog.at_level(logging.ERROR):
        result_nodes = await extractor.acall([node])

    assert len(result_nodes) == 1
    assert "Error during extraction: Simulated LLM apredict error" in caplog.text

    # Test strict raise
    extractor_strict = DynamicLLMPathExtractor(
        llm=FailingMockLLM(), raise_on_error=True
    )
    with pytest.raises(ValueError, match="Simulated LLM apredict error"):
        await extractor_strict.acall([node])


class MixedTripletLLM(MockLLM):
    """Mock LLM returning one malformed triplet next to a valid one."""

    bad_type: Any = None

    async def astructured_predict(self, output_cls, prompt, **kwargs):
        valid = {
            "subject": {"name": "Entity A", "type": "PERSON"},
            "relation": {"type": "BORN_IN"},
            "object": {"name": "Location X", "type": "LOCATION"},
        }
        invalid = {
            **valid,
            "subject": {"name": "Entity B", "type": self.bad_type},
        }
        return output_cls(triplets=[invalid, valid])


def _mixed_llm(bad_type):
    llm = MixedTripletLLM()
    llm.bad_type = bad_type
    return llm


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_type", [None, 42, ["PERSON"], {"kind": "PERSON"}])
async def test_schema_llm_extractor_skips_non_string_triplet_type(bad_type):
    extractor = SchemaLLMPathExtractor(llm=_mixed_llm(bad_type))
    node = (await extractor.acall([TextNode(text="test node")]))[0]

    relations = node.metadata[KG_RELATIONS_KEY]
    assert len(relations) == 1
    assert relations[0].label == "BORN_IN"


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_type", [None, 42])
async def test_schema_llm_extractor_skips_non_string_type_with_raise_on_error(bad_type):
    extractor = SchemaLLMPathExtractor(llm=_mixed_llm(bad_type), raise_on_error=True)
    node = (await extractor.acall([TextNode(text="test node")]))[0]

    relations = node.metadata[KG_RELATIONS_KEY]
    assert len(relations) == 1
    assert relations[0].label == "BORN_IN"

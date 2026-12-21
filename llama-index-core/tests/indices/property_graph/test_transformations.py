import pytest
import logging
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


class NonStringTypeLLM(MockLLM):
    """Mock LLM that returns one valid triplet and one with a non-string type."""

    def __init__(self, bad_type):
        super().__init__()
        self._bad_type = bad_type

    @property
    def metadata(self):
        return MagicMock()

    async def astructured_predict(self, output_cls, *args, **kwargs):
        valid = {
            "subject": {"name": "Entity A", "type": "PERSON"},
            "relation": {"type": "BORN_IN"},
            "object": {"name": "Location X", "type": "LOCATION"},
        }
        invalid = {**valid, "subject": {"name": "Entity B", "type": self._bad_type}}
        # The model returns invalid first, then valid
        return output_cls(triplets=[invalid, valid])


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_type", [None, 42, 3.14])
async def test_schema_llm_nonstring_type_keeps_valid_triplets(bad_type):
    """A non-string type in one triplet must not drop valid sibling triplets.

    Regression for: https://github.com/run-llama/llama_index/issues/25040
    triplet[key]["type"].replace() raised AttributeError for None/int values,
    which escaped the per-triplet try/except and reached the chunk-level
    handler, discarding all triplets including the valid one.
    """
    from llama_index.core.graph_stores.types import KG_RELATIONS_KEY

    extractor = SchemaLLMPathExtractor(llm=NonStringTypeLLM(bad_type))
    nodes = await extractor.acall([TextNode(text="test")])

    assert len(nodes) == 1
    relations = nodes[0].metadata.get(KG_RELATIONS_KEY, [])
    # The valid triplet (Entity A → BORN_IN → Location X) must be kept
    assert len(relations) == 1, (
        f"Expected 1 valid relation but got {len(relations)} for bad_type={bad_type!r}"
    )

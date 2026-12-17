import os
import subprocess
import sys

import pytest

from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.objects.tool_node_mapping import SimpleToolNodeMapping
from llama_index.core.schema import TextNode
from llama_index.core.tools import FunctionTool
from llama_index.core.vector_stores import SimpleVectorStore


@pytest.fixture(scope="module")
def nodes_from_different_hash_seeds():
    script = """
from llama_index.core.objects.tool_node_mapping import convert_tool_to_node
from llama_index.core.tools import FunctionTool

tool = FunctionTool.from_defaults(
    fn=lambda query: query, name="search", description="Search indexed documents"
)
print(convert_tool_to_node(tool).model_dump_json())
"""
    nodes = []
    for seed in ("1", "2"):
        result = subprocess.run(
            [sys.executable, "-c", script],
            env={**os.environ, "PYTHONHASHSEED": seed, "PYTHONDONTWRITEBYTECODE": "1"},
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        nodes.append(TextNode.model_validate_json(result.stdout))
    return nodes


def test_tool_node_id_is_stable_across_hash_seeds(nodes_from_different_hash_seeds):
    first, second = nodes_from_different_hash_seeds

    assert first.node_id == second.node_id
    assert first.text == second.text
    assert first.metadata == second.metadata == {"name": "search"}


def test_reinserting_tool_from_another_process_reuses_vector_entry(
    nodes_from_different_hash_seeds,
):
    first, second = nodes_from_different_hash_seeds
    vector_store = SimpleVectorStore()
    index = VectorStoreIndex(
        [first],
        storage_context=StorageContext.from_defaults(vector_store=vector_store),
        embed_model=MockEmbedding(embed_dim=2),
    )

    index.insert_nodes([second])

    assert len(vector_store.data.embedding_dict) == 1


def test_tool_mapping_still_resolves_tool_and_distinguishes_descriptions():
    tool = FunctionTool.from_defaults(
        fn=lambda query: query, name="search", description="A"
    )
    other = FunctionTool.from_defaults(
        fn=lambda query: query, name="search", description="B"
    )
    mapping = SimpleToolNodeMapping.from_objects([tool])

    assert mapping.from_node(mapping.to_node(tool)) is tool
    assert mapping.to_node(tool).node_id != mapping.to_node(other).node_id

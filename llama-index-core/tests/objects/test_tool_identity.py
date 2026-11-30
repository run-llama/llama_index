"""Regressions for tool metadata boundaries in node identities."""

import pytest

from llama_index.core.embeddings import MockEmbedding
from llama_index.core.indices.vector_store import VectorStoreIndex
from llama_index.core.objects.base import ObjectIndex
from llama_index.core.objects.tool_node_mapping import SimpleToolNodeMapping
from llama_index.core.tools.function_tool import FunctionTool
from llama_index.core.tools.types import ToolMetadata


@pytest.fixture()
def tools_with_matching_concatenated_metadata() -> list[FunctionTool]:
    return [
        FunctionTool.from_defaults(
            fn=lambda: None,
            tool_metadata=ToolMetadata(
                name=name, description=description, fn_schema=None
            ),
        )
        for name, description in [
            ("search", "_docs indexed documents"),
            ("search_docs", " indexed documents"),
        ]
    ]


def test_tool_node_identity_preserves_metadata_boundaries(
    tools_with_matching_concatenated_metadata: list[FunctionTool],
) -> None:
    tools = tools_with_matching_concatenated_metadata
    mapping = SimpleToolNodeMapping.from_objects(tools)
    nodes = [mapping.to_node(tool) for tool in tools]

    assert nodes[0].node_id != nodes[1].node_id
    for tool, node in zip(tools, nodes):
        assert mapping.to_node(tool).node_id == node.node_id
        assert mapping.from_node(node) is tool


def test_object_index_retains_tools_with_matching_concatenated_metadata(
    tools_with_matching_concatenated_metadata: list[FunctionTool],
) -> None:
    tools = tools_with_matching_concatenated_metadata
    index = ObjectIndex.from_objects(
        tools, index_cls=VectorStoreIndex, embed_model=MockEmbedding(embed_dim=8)
    )

    retrieved = index.as_retriever(similarity_top_k=2).retrieve("indexed documents")

    assert {tool.metadata.name for tool in retrieved} == {"search", "search_docs"}

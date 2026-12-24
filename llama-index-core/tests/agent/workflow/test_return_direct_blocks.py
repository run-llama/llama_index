from typing import Any, Sequence

import pytest

from llama_index.core.agent.workflow import (
    AgentOutput,
    AgentWorkflow,
    FunctionAgent,
    ToolCallResult,
)
from llama_index.core.base.llms.types import (
    ChatMessage,
    ContentBlock,
    ImageBlock,
    MessageRole,
    TextBlock,
    ToolCallBlock,
)
from llama_index.core.llms.mock import MockFunctionCallingLLM
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.tools import FunctionTool


@pytest.fixture
def memory() -> ChatMemoryBuffer:
    return ChatMemoryBuffer.from_defaults(token_limit=1024, tokenizer_fn=str.split)


def _call_tool(name: str, **arguments: str) -> MockFunctionCallingLLM:
    def respond(messages: Sequence[ChatMessage], **kwargs: Any) -> ChatMessage:
        call = ToolCallBlock(tool_call_id=name, tool_name=name, tool_kwargs=arguments)
        return ChatMessage(role=MessageRole.ASSISTANT, blocks=[call])

    return MockFunctionCallingLLM(response_generator=respond)


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True], ids=["nonstreaming", "streaming"])
@pytest.mark.parametrize("handoff", [False, True], ids=["single", "handoff"])
@pytest.mark.parametrize(
    ("blocks", "expected_content"),
    [
        pytest.param([TextBlock(text="caption")], "caption", id="text"),
        pytest.param(
            [ImageBlock(url="https://example.org/plot.png")], None, id="image"
        ),
        pytest.param(
            [ImageBlock(url="https://example.org/plot.png"), TextBlock(text="caption")],
            "caption",
            id="image-and-text",
        ),
    ],
)
async def test_return_direct_preserves_response_blocks(
    blocks: list[ContentBlock],
    expected_content: str | None,
    handoff: bool,
    streaming: bool,
    memory: ChatMemoryBuffer,
) -> None:
    def get_plot() -> list[ContentBlock]:
        """Return a plot or its caption."""
        return [block.model_copy() for block in blocks]

    reader = FunctionAgent(
        name="reader",
        description="Returns plots.",
        tools=[FunctionTool.from_defaults(get_plot, return_direct=True)],
        llm=_call_tool("get_plot"),
        streaming=streaming,
    )
    agent: FunctionAgent | AgentWorkflow = reader
    if handoff:
        router = FunctionAgent(
            name="router",
            description="Routes plot requests.",
            can_handoff_to=["reader"],
            llm=_call_tool("handoff", to_agent="reader", reason="Plot requested"),
            streaming=streaming,
        )
        agent = AgentWorkflow(agents=[router, reader], root_agent="router")

    handler = agent.run(user_msg="Show me the plot.", memory=memory)
    calls = [
        event
        async for event in handler.stream_events()
        if isinstance(event, ToolCallResult)
    ]
    result: AgentOutput = await handler

    assert [call.tool_name for call in calls] == (
        ["handoff", "get_plot"] if handoff else ["get_plot"]
    )
    assert result.current_agent_name == reader.name
    assert result.response.role == MessageRole.ASSISTANT
    assert calls[-1].tool_output.blocks == blocks
    assert result.raw == blocks
    assert result.response.blocks == blocks
    assert result.response.content == expected_content
    assert str(result) == (expected_content or "")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("plain text", "plain text"),
        ("", ""),
        ([], ""),
        ([TextBlock(text="one"), TextBlock(text="two")], "one\ntwo"),
    ],
)
async def test_return_direct_keeps_single_text_block(
    value: str | list[TextBlock], expected: str, memory: ChatMemoryBuffer
) -> None:
    def get_text() -> str | list[TextBlock]:
        return value

    agent = FunctionAgent(
        llm=MockFunctionCallingLLM(),
        tools=[FunctionTool.from_defaults(get_text, return_direct=True)],
    )
    result: AgentOutput = await agent.run(user_msg="Get the text.", memory=memory)

    assert result.response.blocks == [TextBlock(text=expected)]
    assert result.response.content == expected
    assert str(result) == expected


@pytest.mark.asyncio
async def test_return_direct_response_edits_leave_tool_result_intact(
    memory: ChatMemoryBuffer,
) -> None:
    def get_plot() -> list[ContentBlock]:
        return [
            TextBlock(text="before"),
            ImageBlock(url="https://example.org/plot.png"),
            TextBlock(text="after"),
        ]

    agent = FunctionAgent(
        llm=MockFunctionCallingLLM(),
        tools=[FunctionTool.from_defaults(get_plot, return_direct=True)],
    )
    result: AgentOutput = await agent.run(user_msg="Get the plot.", memory=memory)

    assert result.response.blocks == get_plot()
    assert result.response.content == "before\nafter"
    first = result.response.blocks[0]
    assert isinstance(first, TextBlock)
    first.text = "edited"
    assert result.raw == get_plot()

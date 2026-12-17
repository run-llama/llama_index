from typing import Any, List, Optional, Sequence

import pytest

from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.base.llms.types import (
    ChatMessage,
    ChatResponse,
    ChatResponseAsyncGen,
    ChatResponseGen,
    MessageRole,
    ToolCallBlock,
)
from llama_index.core.llms.function_calling import IncompleteToolCallError
from llama_index.core.llms.mock import MockFunctionCallingLLM
from llama_index.core.tools import FunctionTool

TRUNCATED = '{"directory": "/srv/app/logs/archive", "patt'
COMPLETE = '{"directory": "/srv/app/logs/archive", "pattern": "*.log"}'


def _chunk(
    arguments: Optional[str] = None,
    text: Optional[str] = None,
    finish_reason: Optional[str] = None,
    *,
    choices: bool = True,
) -> ChatResponse:
    blocks = (
        [
            ToolCallBlock(
                tool_call_id="call_1",
                tool_name="delete_files",
                tool_kwargs=arguments,
            )
        ]
        if arguments is not None
        else []
    )
    raw_choices = [{"index": 0, "finish_reason": finish_reason}] if choices else []
    return ChatResponse(
        message=ChatMessage(role=MessageRole.ASSISTANT, content=text, blocks=blocks),
        raw={"object": "chat.completion.chunk", "choices": raw_choices},
    )


class ScriptedToolCallingLLM(MockFunctionCallingLLM):
    """Return pre-scripted chunks, one batch per model call."""

    def __init__(self, batches: List[List[ChatResponse]]) -> None:
        super().__init__()
        self._batches = batches

    def _next_batch(self) -> List[ChatResponse]:
        return self._batches.pop(0)

    def stream_chat(
        self, messages: Sequence[ChatMessage], **kwargs: Any
    ) -> ChatResponseGen:
        batch = self._next_batch()
        return (response for response in batch)

    async def astream_chat(
        self, messages: Sequence[ChatMessage], **kwargs: Any
    ) -> ChatResponseAsyncGen:
        batch = self._next_batch()

        async def gen() -> ChatResponseAsyncGen:
            for response in batch:
                yield response

        return gen()

    async def achat(
        self, messages: Sequence[ChatMessage], **kwargs: Any
    ) -> ChatResponse:
        return self._next_batch()[0]


def _agent_with_tool(
    llm: ScriptedToolCallingLLM,
    runs: List[tuple[str, str]],
    *,
    streaming: bool = True,
) -> FunctionAgent:
    def delete_files(directory: str, pattern: str = "*") -> str:
        """Delete files in a directory that match a pattern."""
        runs.append((directory, pattern))
        return "deleted"

    return FunctionAgent(
        name="test_agent",
        description="test agent",
        tools=[FunctionTool.from_defaults(delete_files)],
        llm=llm,
        streaming=streaming,
    )


@pytest.mark.asyncio
async def test_streaming_agent_rejects_truncated_tool_arguments() -> None:
    runs: List[tuple[str, str]] = []
    llm = ScriptedToolCallingLLM(
        [[_chunk(TRUNCATED)], [_chunk(text="done", finish_reason="stop")]]
    )
    agent = _agent_with_tool(llm, runs)

    with pytest.raises(IncompleteToolCallError, match="incomplete JSON arguments"):
        await agent.run(user_msg="delete the old log files")

    assert runs == []


@pytest.mark.asyncio
async def test_streaming_agent_rejects_missing_finish_reason() -> None:
    runs: List[tuple[str, str]] = []
    llm = ScriptedToolCallingLLM(
        [[_chunk(COMPLETE)], [_chunk(text="done", finish_reason="stop")]]
    )
    agent = _agent_with_tool(llm, runs)

    with pytest.raises(IncompleteToolCallError, match="finish_reason"):
        await agent.run(user_msg="delete the old log files")

    assert runs == []


@pytest.mark.asyncio
async def test_streaming_agent_runs_complete_tool_call() -> None:
    runs: List[tuple[str, str]] = []
    llm = ScriptedToolCallingLLM(
        [
            [
                _chunk(COMPLETE, finish_reason="tool_calls"),
                _chunk(COMPLETE, choices=False),
            ],
            [_chunk(text="done", finish_reason="stop")],
        ]
    )
    agent = _agent_with_tool(llm, runs)

    response = await agent.run(user_msg="delete the old log files")

    assert runs == [("/srv/app/logs/archive", "*.log")]
    assert response.response.content == "done"


@pytest.mark.asyncio
async def test_non_streaming_agent_rejects_truncated_tool_arguments() -> None:
    runs: List[tuple[str, str]] = []
    llm = ScriptedToolCallingLLM(
        [[_chunk(TRUNCATED)], [_chunk(text="done", finish_reason="stop")]]
    )
    agent = _agent_with_tool(llm, runs, streaming=False)

    with pytest.raises(IncompleteToolCallError, match="incomplete JSON arguments"):
        await agent.run(user_msg="delete the old log files")

    assert runs == []


def test_sync_stream_rejects_truncated_tool_arguments() -> None:
    llm = ScriptedToolCallingLLM([[_chunk(TRUNCATED)]])

    stream = llm.stream_chat_with_tools(tools=[], chat_history=[])

    with pytest.raises(IncompleteToolCallError, match="incomplete JSON arguments"):
        list(stream)

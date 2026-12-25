"""Test tools."""

import asyncio
from typing import Type, cast

import pytest
from llama_index.core.base.response.schema import AsyncStreamingResponse
from llama_index.core.bridge.pydantic import BaseModel
from llama_index.core.query_engine.custom import CustomQueryEngine
from llama_index.core.tools.query_engine import QueryEngineTool


class MockQueryEngine(CustomQueryEngine):
    """Custom query engine."""

    def custom_query(self, query_str: str) -> str:
        """Query."""
        return "custom_" + query_str


def test_query_engine_tool() -> None:
    """Test query engine tool."""
    query_engine = MockQueryEngine()  # type: ignore[call-arg]

    query_tool = QueryEngineTool.from_defaults(query_engine)

    # make sure both input formats work given function schema that assumes defaults
    response = query_tool("hello world")
    assert str(response) == "custom_hello world"
    response = query_tool(input="foo")
    assert str(response) == "custom_foo"

    fn_schema_cls = cast(Type[BaseModel], query_tool.metadata.fn_schema)
    fn_schema_obj = cast(BaseModel, fn_schema_cls(input="bar"))
    response = query_tool(**fn_schema_obj.model_dump())
    assert str(response) == "custom_bar"

    # test resolve input errors
    query_tool = QueryEngineTool.from_defaults(query_engine)
    response = query_tool(tmp="hello world")
    assert str(response) == "custom_{'tmp': 'hello world'}"

    with pytest.raises(ValueError):
        query_tool = QueryEngineTool.from_defaults(
            query_engine, resolve_input_errors=False
        )
        response = query_tool(tmp="hello world")


class MockAsyncStreamingQueryEngine(MockQueryEngine):
    async def acustom_query(self, query_str: str) -> AsyncStreamingResponse:
        loop = asyncio.get_running_loop()
        pending = loop.create_future()

        async def tokens():
            yield "first "
            loop.call_soon_threadsafe(pending.set_result, query_str)
            yield await pending

        return AsyncStreamingResponse(
            response_gen=tokens(), metadata={"test": "loop-bound"}
        )


@pytest.mark.asyncio
async def test_query_engine_tool_acall_on_query_event_loop() -> None:
    tool = QueryEngineTool.from_defaults(
        MockAsyncStreamingQueryEngine(), name="streaming_query"
    )

    result = await tool.acall(input="answer")

    assert result.content == "first answer"
    assert result.tool_name == "streaming_query"
    assert result.raw_input == {"input": "answer"}
    assert isinstance(result.raw_output, AsyncStreamingResponse)
    assert result.raw_output.metadata == {"test": "loop-bound"}
    assert result.raw_output.response_txt == "first answer"
    assert str(await result.raw_output.get_response()) == result.content


@pytest.mark.asyncio
async def test_query_engine_tool_acall_non_streaming() -> None:
    tool = QueryEngineTool.from_defaults(MockQueryEngine())
    result = await tool.acall("answer")
    assert result.content == "custom_answer"


@pytest.mark.asyncio
async def test_query_engine_tool_acall_empty_stream() -> None:
    class EmptyStreamEngine(MockQueryEngine):
        async def acustom_query(self, query_str: str) -> AsyncStreamingResponse:
            async def tokens():
                for token in ():
                    yield token

            return AsyncStreamingResponse(response_gen=tokens())

    result = await QueryEngineTool.from_defaults(EmptyStreamEngine()).acall("answer")
    assert result.content == "None"
    assert result.raw_output.response_txt == ""

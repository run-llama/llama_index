import os
from typing import Annotated, Any, AsyncIterator
from unittest.mock import Mock

import pytest
from ollama import AsyncClient, Client

from llama_index.core.base.llms.types import ThinkingBlock, TextBlock, ToolCallBlock
from llama_index.core.base.llms.base import BaseLLM
from llama_index.core.bridge.pydantic import BaseModel, Field
from llama_index.core.llms import ChatMessage
from llama_index.core.tools import FunctionTool
from llama_index.llms.ollama import Ollama

test_model = os.environ.get("OLLAMA_TEST_MODEL", "llama3.1:latest")
thinking_test_model = os.environ.get("OLLAMA_THINKING_TEST_MODEL", "qwen3:0.6b")
thinking_level_model = os.environ.get("THINKING_LEVEL_MODEL", "gpt-oss:20b")
client = None
available_models = []

try:
    client = Client()
    models = client.list()
    available_models = [model.model for model in models["models"]]

    model_found = test_model in available_models

    if not model_found:
        client = None  # type: ignore
except Exception:
    client = None  # type: ignore


class Song(BaseModel):
    """A song with name and artist."""

    artist_name: str = Field(description="The name of the artist")
    song_name: str = Field(description="The name of the song")


def generate_song(
    artist_name: Annotated[str, "The name of the artist"],
    song_name: Annotated[str, "The name of the song"],
) -> Song:
    """Generates a song with provided name and artist."""
    return Song(artist_name=artist_name, song_name=song_name)


tool = FunctionTool.from_defaults(fn=generate_song)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["chat", "stream_chat", "achat", "astream_chat"])
async def test_chat_with_tools_forwards_request_controls(mode: str) -> None:
    response = {"message": {"role": "assistant", "content": "patch"}}
    client_mock = Mock(spec=Client)
    async_client_mock = Mock(spec=AsyncClient)
    client_mock.chat.return_value = (
        iter([response]) if mode == "stream_chat" else response
    )

    async def chunks() -> AsyncIterator[dict[str, Any]]:
        yield response

    async_client_mock.chat.return_value = (
        chunks() if mode == "astream_chat" else response
    )
    llm = Ollama(
        model="local-coder",
        context_window=4096,
        thinking="high",
        client=client_mock,
        async_client=async_client_mock,
    )
    schema = {"type": "object", "properties": {"patch": {"type": "string"}}}
    kwargs = {
        "user_msg": "Generate a patch.",
        "think": "low",
        "format": schema,
        "options": {"temperature": 0.0, "seed": 7},
        "keep_alive": "10m",
    }
    if mode == "chat":
        llm.chat_with_tools([tool], **kwargs)
    elif mode == "stream_chat":
        list(llm.stream_chat_with_tools([tool], **kwargs))
    elif mode == "achat":
        await llm.achat_with_tools([tool], **kwargs)
    else:
        stream = await llm.astream_chat_with_tools([tool], **kwargs)
        async for _ in stream:
            pass
    mock = async_client_mock if mode.startswith("a") else client_mock
    mock.chat.assert_called_once()
    assert mock.chat.call_args.kwargs["think"] == "low"
    assert mock.chat.call_args.kwargs["format"] == schema
    assert mock.chat.call_args.kwargs["options"] == {
        "temperature": 0.0,
        "num_ctx": 4096,
        "seed": 7,
    }
    assert mock.chat.call_args.kwargs["keep_alive"] == "10m"
    assert mock.chat.call_args.kwargs["tools"] == [
        tool.metadata.to_openai_tool(skip_length_check=True)
    ]


def test_prepare_chat_with_tools_keeps_caller_history_unchanged() -> None:
    llm = Ollama(model="local-coder", context_window=4096)
    history = [ChatMessage(role="user", content="Original task")]
    for request in ("First request", "Second request"):
        params = llm._prepare_chat_with_tools(
            [tool], user_msg=request, chat_history=history
        )
        assert history == [ChatMessage(role="user", content="Original task")]
        assert [message.content for message in params["messages"]] == [
            "Original task",
            request,
        ]


def test_embedding_class() -> None:
    names_of_base_classes = [b.__name__ for b in Ollama.__mro__]
    assert BaseLLM.__name__ in names_of_base_classes


@pytest.mark.skipif(
    client is None, reason="Ollama client is not available or test model is missing"
)
def test_ollama_chat() -> None:
    llm = Ollama(model=test_model)
    response = llm.chat([ChatMessage(role="user", content="Hello!")])
    assert response is not None
    assert str(response).strip() != ""


@pytest.mark.skipif(
    client is None, reason="Ollama client is not available or test model is missing"
)
def test_ollama_complete() -> None:
    llm = Ollama(model=test_model)
    response = llm.complete("Hello!")
    assert response is not None
    assert str(response).strip() != ""


@pytest.mark.skipif(
    client is None, reason="Ollama client is not available or test model is missing"
)
def test_ollama_stream_chat() -> None:
    llm = Ollama(model=test_model)
    response = llm.stream_chat([ChatMessage(role="user", content="Hello!")])
    for r in response:
        assert r is not None
        assert r.delta is not None
        assert str(r).strip() != ""


@pytest.mark.skipif(
    client is None, reason="Ollama client is not available or test model is missing"
)
def test_ollama_stream_complete() -> None:
    llm = Ollama(model=test_model)
    response = llm.stream_complete("Hello!")
    for r in response:
        assert r is not None
        assert r.delta is not None
        assert str(r).strip() != ""


@pytest.mark.skipif(
    client is None, reason="Ollama client is not available or test model is missing"
)
@pytest.mark.asyncio
async def test_ollama_async_chat() -> None:
    llm = Ollama(model=test_model)
    response = await llm.achat([ChatMessage(role="user", content="Hello!")])
    assert response is not None
    assert str(response).strip() != ""


@pytest.mark.skipif(
    client is None, reason="Ollama client is not available or test model is missing"
)
@pytest.mark.asyncio
async def test_ollama_async_complete() -> None:
    llm = Ollama(model=test_model)
    response = await llm.acomplete("Hello!")
    assert response is not None
    assert str(response).strip() != ""


@pytest.mark.skipif(
    client is None, reason="Ollama client is not available or test model is missing"
)
@pytest.mark.asyncio
async def test_ollama_async_stream_chat() -> None:
    llm = Ollama(model=test_model)
    response = await llm.astream_chat([ChatMessage(role="user", content="Hello!")])
    async for r in response:
        assert r is not None
        assert r.delta is not None
        assert str(r).strip() != ""


@pytest.mark.skipif(
    client is None, reason="Ollama client is not available or test model is missing"
)
@pytest.mark.asyncio
async def test_ollama_async_stream_complete() -> None:
    llm = Ollama(model=test_model)
    response = await llm.astream_complete("Hello!")
    async for r in response:
        assert r is not None
        assert r.delta is not None
        assert str(r).strip() != ""


@pytest.mark.skipif(
    client is None, reason="Ollama client is not available or test model is missing"
)
def test_chat_with_tools() -> None:
    llm = Ollama(model=test_model, context_window=8000)
    response = llm.chat_with_tools(
        [tool], user_msg="Hello! Generate a random artist and song."
    )
    tool_calls = llm.get_tool_calls_from_response(response)
    assert len(tool_calls) == 1
    assert tool_calls[0].tool_name == tool.metadata.name

    tool_result = tool(**tool_calls[0].tool_kwargs)
    assert tool_result.raw_output is not None
    assert isinstance(tool_result.raw_output, Song)


@pytest.mark.skipif(
    client is None, reason="Ollama client is not available or test model is missing"
)
def test_stream_chat_with_tools() -> None:
    """Makes sure that stream chat with tools returns tool call message without any errors"""
    llm = Ollama(model=test_model, context_window=8000)
    response = llm.stream_chat_with_tools(
        [tool], user_msg="Hello! Generate a random artist and song."
    )

    for r in response:
        tool_calls = llm.get_tool_calls_from_response(r)
        assert len(tool_calls) == 1
        assert tool_calls[0].tool_name == tool.metadata.name

        tool_result = tool(**tool_calls[0].tool_kwargs)
        assert tool_result.raw_output is not None
        assert isinstance(tool_result.raw_output, Song)


@pytest.mark.skipif(
    client is None, reason="Ollama client is not available or test model is missing"
)
@pytest.mark.asyncio
async def test_async_chat_with_tools() -> None:
    llm = Ollama(model=test_model, context_window=8000)
    response = await llm.achat_with_tools(
        [tool], user_msg="Hello! Generate a random artist and song."
    )
    tool_calls = llm.get_tool_calls_from_response(response)
    assert len(tool_calls) == 1
    assert tool_calls[0].tool_name == tool.metadata.name

    tool_result = tool(**tool_calls[0].tool_kwargs)
    assert tool_result.raw_output is not None
    assert isinstance(tool_result.raw_output, Song)


@pytest.mark.skipif(
    thinking_test_model not in available_models,
    reason="Thinking test model is not available",
)
def test_chat_with_think() -> None:
    llm = Ollama(model=thinking_test_model, thinking=True, request_timeout=360)
    response = llm.chat(
        [ChatMessage(role="user", content="Hello! What is 32 * 4?")], think=False
    )
    assert response is not None
    assert str(response).strip() != ""
    assert (
        len(
            [
                block
                for block in response.message.blocks
                if isinstance(block, ThinkingBlock)
            ]
        )
        > 0
    )
    assert (
        "".join(
            [
                block.content or ""
                for block in response.message.blocks
                if isinstance(block, ThinkingBlock)
            ]
        )
        != ""
    )


@pytest.mark.skipif(
    thinking_level_model not in available_models,
    reason="Thinking model that supports levels like 'low', 'medium', 'high' not available",
)
def test_chat_with_thinking_level() -> None:
    """
    Mainly to test that chat models that allow thinking levels like low, medium, and high does not error out from
    pydantic.  Also checks the length of the thinking blocks
    """
    llm = Ollama(model=thinking_level_model, thinking="low", request_timeout=360)
    response_low = llm.chat(
        [
            ChatMessage(
                role="user",
                content="What would you say if I said 1 + 1 = 3?  Respond in one sentence.",
            )
        ]
    )

    llm = Ollama(model=thinking_level_model, thinking="high", request_timeout=360)
    response_high = llm.chat(
        [
            ChatMessage(
                role="user",
                content="What would you say if I said 1 + 1 = 3?  Respond in one sentence.",
            )
        ]
    )
    assert response_low is not None
    assert response_high is not None

    thinking_block_low = next(
        (
            block
            for block in response_low.message.blocks
            if isinstance(block, ThinkingBlock)
        ),
        None,
    )
    thinking_block_high = next(
        (
            block
            for block in response_high.message.blocks
            if isinstance(block, ThinkingBlock)
        ),
        None,
    )
    assert thinking_block_low is not None
    assert thinking_block_high is not None

    assert len(thinking_block_high.content) > len(thinking_block_low.content)


@pytest.mark.skipif(
    thinking_test_model not in available_models,
    reason="Thinking test model is not available",
)
def test_chat_with_thinking_input() -> None:
    llm = Ollama(model=thinking_test_model, thinking=True, request_timeout=360)
    response = llm.chat(
        [
            ChatMessage(role="user", content="Hello! What is 32 * 4?"),
            ChatMessage(
                role="assistant",
                blocks=[
                    ThinkingBlock(
                        content="The user is asking me to multiply two numbers, so I should reply concisely"
                    ),
                    TextBlock(text="128"),
                ],
            ),
            ChatMessage(
                role="user",
                content="Based on your previous reasoning, can you now tell me the result of 50*200?",
            ),
        ],
        think=False,
    )
    assert response is not None
    assert str(response).strip() != ""
    assert (
        len(
            [
                block
                for block in response.message.blocks
                if isinstance(block, ThinkingBlock)
            ]
        )
        > 0
    )
    assert (
        "".join(
            [
                block.content or ""
                for block in response.message.blocks
                if isinstance(block, ThinkingBlock)
            ]
        )
        != ""
    )


@pytest.mark.skipif(
    thinking_test_model not in available_models,
    reason="Thinking test model is not available",
)
@pytest.mark.asyncio
async def test_async_chat_with_think() -> None:
    llm = Ollama(model=thinking_test_model, thinking=True)
    response = await llm.achat(
        [ChatMessage(role="user", content="Hello! What is 32 * 4?")], think=False
    )
    assert response is not None
    assert str(response).strip() != ""
    assert (
        len(
            [
                block
                for block in response.message.blocks
                if isinstance(block, ThinkingBlock)
            ]
        )
        > 0
    )
    assert (
        "".join(
            [
                block.content or ""
                for block in response.message.blocks
                if isinstance(block, ThinkingBlock)
            ]
        )
        != ""
    )


@pytest.mark.skipif(
    client is None, reason="Ollama client is not available or test model is missing"
)
def test_chat_with_tools_returns_empty_array_if_no_tools_were_called() -> None:
    """Make sure get_tool_calls_from_response can gracefully handle no tools in response"""
    llm = Ollama(model=test_model, context_window=1000)
    response = llm.chat(
        tools=[],
        messages=[
            ChatMessage(
                role="system",
                content="You are a useful tool calling agent.",
            ),
            ChatMessage(role="user", content="Hello, how are you?"),
        ],
    )

    assert response.message.additional_kwargs.get("tool_calls", []) == []

    tool_calls = llm.get_tool_calls_from_response(response, error_on_no_tool_call=False)
    assert len(tool_calls) == 0


@pytest.mark.skipif(
    client is None, reason="Ollama client is not available or test model is missing"
)
@pytest.mark.asyncio
async def test_async_chat_with_tools_returns_empty_array_if_no_tools_were_called() -> (
    None
):
    """
    Test that achat returns [] for no tool calls since subsequent processes expect []
    instead of None
    """
    llm = Ollama(model=test_model, context_window=1000)
    response = await llm.achat(
        tools=[],
        messages=[
            ChatMessage(
                role="system",
                content="You are a useful tool calling agent.",
            ),
            ChatMessage(role="user", content="Hello, how are you?"),
        ],
    )
    assert (
        len(
            [
                block
                for block in response.message.blocks
                if isinstance(block, ToolCallBlock)
            ]
        )
        == 0
    )


@pytest.mark.skipif(
    thinking_test_model not in available_models,
    reason="Thinking test model is not available",
)
@pytest.mark.asyncio
async def test_chat_methods_with_tool_input() -> None:
    llm = Ollama(model=thinking_test_model)
    input_messages = [
        ChatMessage(
            role="user",
            content="Hello, can you tell me what is the weather today in London?",
        ),
        ChatMessage(
            role="assistant",
            blocks=[
                ThinkingBlock(
                    content="The user is asking for the weather in London, so I should use the get_weather tool"
                ),
                ToolCallBlock(
                    tool_name="get_weather_tool", tool_kwargs={"location": "London"}
                ),
                TextBlock(
                    text="The weather in London is rainy with a temperature of 15°C."
                ),
            ],
        ),
        ChatMessage(
            role="user",
            content="Can you tell me what input did you give to the 'get_weather' tool? (do not call any other tool)",
        ),
    ]
    response = llm.chat(messages=input_messages)
    assert response.message.content is not None
    assert (
        len(
            [
                block
                for block in response.message.blocks
                if isinstance(block, ToolCallBlock)
            ]
        )
        == 0
    )
    aresponse = await llm.achat(messages=input_messages)
    assert aresponse.message.content is not None
    assert (
        len(
            [
                block
                for block in aresponse.message.blocks
                if isinstance(block, ToolCallBlock)
            ]
        )
        == 0
    )
    response_stream = llm.stream_chat(messages=input_messages)
    blocks = []
    for r in response_stream:
        blocks.extend(r.message.blocks)
    assert len([block for block in blocks if isinstance(block, TextBlock)]) > 0
    assert len([block for block in blocks if isinstance(block, ToolCallBlock)]) == 0
    aresponse_stream = await llm.astream_chat(messages=input_messages)
    ablocks = []
    async for r in aresponse_stream:
        ablocks.extend(r.message.blocks)
    assert len([block for block in ablocks if isinstance(block, TextBlock)]) > 0
    assert len([block for block in ablocks if isinstance(block, ToolCallBlock)]) == 0

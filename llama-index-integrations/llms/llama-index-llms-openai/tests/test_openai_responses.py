import os
import httpx
import pytest
from unittest.mock import MagicMock, patch

from pathlib import Path
from typing import List
from llama_index.core.base.llms.types import (
    ChatMessage,
    MessageRole,
    TextBlock,
    DocumentBlock,
    ChatResponse,
    ThinkingBlock,
    ToolCallBlock,
)

from llama_index.llms.openai.responses import OpenAIResponses, ResponseFunctionToolCall
from llama_index.llms.openai.utils import to_openai_message_dicts, O1_MODELS
from llama_index.core.tools import FunctionTool
from llama_index.core.prompts import PromptTemplate
from openai.types.responses.response_reasoning_item import Content, Summary
from openai.types.responses import (
    ResponseOutputMessage,
    ResponseTextDeltaEvent,
    ResponseFunctionCallArgumentsDeltaEvent,
    ResponseOutputTextAnnotationAddedEvent,
    ResponseFunctionCallArgumentsDoneEvent,
    ResponseReasoningItem,
    ResponseOutputItem,
    ResponseOutputText,
    ResponseOutputItemDoneEvent,
)
from pydantic import BaseModel, Field

# Skip markers for tests requiring API keys
SKIP_OPENAI_TESTS = not os.environ.get("OPENAI_API_KEY")


@pytest.fixture
def default_responses_llm():
    """Create a default OpenAIResponses instance with mocked clients."""
    with patch("llama_index.llms.openai.responses.SyncOpenAI"):
        with patch("llama_index.llms.openai.responses.AsyncOpenAI"):
            llm = OpenAIResponses(
                model="gpt-4o-mini",
                api_key="fake-api-key",
                api_base="https://api.openai.com/v1",
                api_version="2023-05-15",
            )
    return llm


def test_init_and_properties(default_responses_llm):
    """Test initialization and property access."""
    llm = default_responses_llm

    assert llm.model == "gpt-4o-mini"
    assert llm.temperature == 0.1
    assert llm.max_retries == 3

    metadata = llm.metadata
    assert metadata.model_name == "gpt-4o-mini"
    assert metadata.is_chat_model is True


def test_get_model_name():
    """Test different model name formats are properly handled."""
    with patch("llama_index.llms.openai.responses.SyncOpenAI"):
        with patch("llama_index.llms.openai.responses.AsyncOpenAI"):
            # Standard model
            llm = OpenAIResponses(model="gpt-4o-mini")
            assert llm._get_model_name() == "gpt-4o-mini"

            # Legacy fine-tuning format
            llm = OpenAIResponses(model="ft-model:gpt-4")
            assert llm._get_model_name() == "ft-model"

            # New fine-tuning format
            llm = OpenAIResponses(model="ft:gpt-4:org:custom:id")
            assert llm._get_model_name() == "gpt-4"


def test_get_model_kwargs(default_responses_llm):
    """Test model kwargs generation."""
    llm = default_responses_llm
    kwargs = llm._get_model_kwargs()

    assert kwargs["model"] == "gpt-4o-mini"

    custom_kwargs = llm._get_model_kwargs(top_p=0.8, max_output_tokens=100)
    assert custom_kwargs["max_output_tokens"] == 100


def test_get_model_kwargs_excludes_params_with_reasoning(default_responses_llm):
    """Test that certain parameters are excluded when reasoning_options is set."""
    llm = default_responses_llm
    llm.reasoning_options = {"effort": "low"}

    kwargs = llm._get_model_kwargs()

    assert "top_p" not in kwargs
    assert "temperature" not in kwargs
    assert "presence_penalty" not in kwargs
    assert "frequency_penalty" not in kwargs

    assert "model" in kwargs
    assert "max_output_tokens" in kwargs

    if llm.model in O1_MODELS:
        assert "reasoning" in kwargs
        assert kwargs["reasoning"] == {"effort": "low"}
    else:
        assert "reasoning" not in kwargs


@pytest.mark.parametrize(
    "model", ["gpt-6-astra", "gpt-6-sol", "gpt-6-luna", "gpt-6.1-sol"]
)
def test_get_model_kwargs_excludes_temperature_for_gpt_6(model):
    with patch("llama_index.llms.openai.responses.SyncOpenAI"):
        with patch("llama_index.llms.openai.responses.AsyncOpenAI"):
            llm = OpenAIResponses(model=model, api_key="fake-api-key")

    kwargs = llm._get_model_kwargs()

    assert kwargs["model"] == model
    assert "temperature" not in kwargs
    assert "top_p" not in kwargs


def test_get_model_kwargs_with_tools_none(default_responses_llm):
    """Test model kwargs generation when tools is explicitly None.

    This can happen when _prepare_chat_with_tools is called with an empty
    tools list, which sets tools to None. The _get_model_kwargs method
    should handle this gracefully.
    """
    llm = default_responses_llm
    kwargs = llm._get_model_kwargs(tools=None)

    assert kwargs["tools"] == []


def test_parse_response_output():
    """Test parsing response output into ChatResponse."""
    # Create mock output items
    output = [
        ResponseOutputMessage(
            type="message",
            content=[{"type": "output_text", "text": "Hello world", "annotations": []}],
            role="assistant",
            id="123",
            status="completed",
        )
    ]

    with patch("llama_index.llms.openai.responses.SyncOpenAI"):
        with patch("llama_index.llms.openai.responses.AsyncOpenAI"):
            llm = OpenAIResponses(model="gpt-4o-mini")
            chat_response = llm._parse_response_output(output)

    assert chat_response.message.role == MessageRole.ASSISTANT
    assert len(chat_response.message.blocks) == 1
    assert isinstance(chat_response.message.blocks[0], TextBlock)
    assert chat_response.message.blocks[0].text == "Hello world"


def test_process_response_event():
    """Test the static process_response_event method for streaming responses."""
    # Initial state
    built_in_tool_calls = []
    additional_kwargs = {}
    current_tool_call = None

    # Test text delta event
    event = ResponseTextDeltaEvent(
        content_index=0,
        item_id="123",
        output_index=0,
        delta="Hello",
        type="response.output_text.delta",
        sequence_number=1,
        logprobs=[],
    )

    result = OpenAIResponses.process_response_event(
        event=event,
        built_in_tool_calls=built_in_tool_calls,
        additional_kwargs=additional_kwargs,
        current_tool_call=current_tool_call,
        track_previous_responses=False,
    )

    updated_blocks, _, _, _, _, delta = result
    assert updated_blocks == [TextBlock(text="Hello")]
    assert delta == "Hello"

    event = ResponseOutputItemDoneEvent(
        item=ResponseReasoningItem(
            id="1",
            summary=[],
            type="reasoning",
            content=[
                Content(text="hello world", type="reasoning_text"),
                Content(text="this is a test", type="reasoning_text"),
            ],
            encrypted_content=None,
            status=None,
        ),
        output_index=1,
        sequence_number=1,
        type="response.output_item.done",
    )

    result = OpenAIResponses.process_response_event(
        event=event,
        built_in_tool_calls=built_in_tool_calls,
        additional_kwargs=additional_kwargs,
        current_tool_call=current_tool_call,
        track_previous_responses=False,
    )

    updated_blocks, _, _, _, _, _ = result
    assert updated_blocks == [
        ThinkingBlock(
            block_type="thinking",
            content="hello world\nthis is a test",
            num_tokens=None,
            additional_information={
                "id": "1",
                "type": "reasoning",
                "encrypted_content": None,
                "status": None,
            },
        )
    ]

    # Test function call arguments delta
    current_tool_call = ResponseFunctionToolCall(
        id="call_123",
        call_id="123",
        type="function_call",
        name="test_function",
        arguments="",
        status="in_progress",
    )

    event = ResponseFunctionCallArgumentsDeltaEvent(
        item_id="123",
        output_index=0,
        type="response.function_call_arguments.delta",
        delta='{"arg": "value"',
        sequence_number=1,
    )

    result = OpenAIResponses.process_response_event(
        event=event,
        built_in_tool_calls=built_in_tool_calls,
        additional_kwargs=additional_kwargs,
        current_tool_call=current_tool_call,
        track_previous_responses=False,
    )

    _, _, _, updated_call, _, _ = result
    assert updated_call.arguments == '{"arg": "value"'

    # Test function call arguments done
    event = ResponseFunctionCallArgumentsDoneEvent(
        name="test_function",
        item_id="123",
        output_index=0,
        type="response.function_call_arguments.done",
        arguments='{"arg": "value"}',
        sequence_number=1,
    )

    result = OpenAIResponses.process_response_event(
        event=event,
        built_in_tool_calls=built_in_tool_calls,
        additional_kwargs=additional_kwargs,
        current_tool_call=updated_call,
        track_previous_responses=False,
    )

    final_blocks, _, _, final_current_call, _, _ = result
    completed_tool_calls = [
        block for block in final_blocks if isinstance(block, ToolCallBlock)
    ]
    assert len(completed_tool_calls) == 1
    assert completed_tool_calls[0].tool_kwargs == '{"arg": "value"}'
    assert completed_tool_calls[0].tool_call_id == "123"
    assert completed_tool_calls[0].tool_name == "test_function"
    assert final_current_call is None


def test_process_response_event_with_text_annotation():
    """Test process_response_event handles ResponseOutputTextAnnotationAddedEvent."""
    built_in_tool_calls = []
    additional_kwargs = {}
    current_tool_call = None

    # Create a dummy annotation event
    event = ResponseOutputTextAnnotationAddedEvent(
        item_id="123",
        output_index=0,
        content_index=0,
        annotation_index=0,
        type="response.output_text.annotation.added",
        annotation={
            "type": "url_citation",
            "start_index": 0,
            "end_index": 5,
            "title": "Example",
            "url": "https://example.com",
        },
        sequence_number=1,
    )

    result = OpenAIResponses.process_response_event(
        event=event,
        built_in_tool_calls=built_in_tool_calls,
        additional_kwargs=additional_kwargs,
        current_tool_call=current_tool_call,
        track_previous_responses=False,
    )

    # The annotation should be added to additional_kwargs["annotations"]
    _, _, updated_additional_kwargs, _, _, _ = result
    assert "annotations" in updated_additional_kwargs
    assert len(updated_additional_kwargs["annotations"]) == 1
    stored = updated_additional_kwargs["annotations"][0]
    # openai<3 types this field as bare ``object`` and leaves the dict alone;
    # openai>=3 parses it into a discriminated annotation model.
    stored = stored if isinstance(stored, dict) else stored.model_dump()
    assert stored["type"] == "url_citation"
    assert stored["url"] == "https://example.com"


def test_get_tool_calls_from_response():
    """Test extracting tool calls from a chat response."""
    # Create a mock chat response with tool calls
    chat_response = MagicMock()
    chat_response.message.blocks = [
        ToolCallBlock(
            tool_call_id="123",
            tool_name="test_function",
            tool_kwargs='{"arg1": "value1", "arg2": 42}',
        )
    ]

    with patch("llama_index.llms.openai.responses.SyncOpenAI"):
        with patch("llama_index.llms.openai.responses.AsyncOpenAI"):
            llm = OpenAIResponses(model="gpt-4o-mini")
            tool_selections = llm.get_tool_calls_from_response(chat_response)

    assert len(tool_selections) == 1
    assert tool_selections[0].tool_id == "123"
    assert tool_selections[0].tool_name == "test_function"
    assert tool_selections[0].tool_kwargs == {"arg1": "value1", "arg2": 42}


def test_prepare_chat_with_tools(default_responses_llm):
    """Test preparing a chat with tools."""

    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    tool = FunctionTool.from_defaults(fn=add)

    result = default_responses_llm._prepare_chat_with_tools(
        tools=[tool],
        user_msg="What is 2+2?",
        allow_parallel_tool_calls=False,
    )

    assert len(result["tools"]) == 1
    assert result["tools"][0]["type"] == "function"
    assert result["tools"][0]["name"] == "add"
    assert result["parallel_tool_calls"] is False

    # Check that the message was properly formatted
    assert len(result["messages"]) == 1
    assert result["messages"][0].role == MessageRole.USER
    assert result["messages"][0].content == "What is 2+2?"


def test_prepare_chat_with_tools_tool_required():
    """Test that tool_required=True is correctly passed to the API request in OpenAIResponses."""
    # Create mock clients to avoid API calls
    mock_sync_client = MagicMock()
    mock_async_client = MagicMock()

    llm = OpenAIResponses(api_key="test-key")
    llm._client = mock_sync_client
    llm._aclient = mock_async_client

    # Create a simple tool for testing
    def search(query: str) -> str:
        """Search for information about a query."""
        return f"Results for {query}"

    search_tool = FunctionTool.from_defaults(
        fn=search, name="search_tool", description="A tool for searching information"
    )

    # Test with tool_required=True
    result = llm._prepare_chat_with_tools(tools=[search_tool], tool_required=True)

    assert result["tool_choice"] == "required"
    assert len(result["tools"]) == 1
    assert result["tools"][0]["name"] == "search_tool"


def test_prepare_chat_with_tools_tool_not_required():
    """Test that tool_required=False is correctly passed to the API request in OpenAIResponses."""
    # Create mock clients to avoid API calls
    mock_sync_client = MagicMock()
    mock_async_client = MagicMock()

    llm = OpenAIResponses(api_key="test-key")
    llm._client = mock_sync_client
    llm._aclient = mock_async_client

    # Create a simple tool for testing
    def search(query: str) -> str:
        """Search for information about a query."""
        return f"Results for {query}"

    search_tool = FunctionTool.from_defaults(
        fn=search, name="search_tool", description="A tool for searching information"
    )

    # Test with tool_required=False (default)
    result = llm._prepare_chat_with_tools(tools=[search_tool], tool_required=False)

    assert result["tool_choice"] == "auto"
    assert len(result["tools"]) == 1
    assert result["tools"][0]["name"] == "search_tool"


def test_prepare_chat_with_tools_explicit_tool_choice_overrides_tool_required():
    """Test that explicit tool_choice overrides tool_required in OpenAIResponses."""
    # Create mock clients to avoid API calls
    mock_sync_client = MagicMock()
    mock_async_client = MagicMock()

    llm = OpenAIResponses(api_key="test-key")
    llm._client = mock_sync_client
    llm._aclient = mock_async_client

    # Create a simple tool for testing
    def search(query: str) -> str:
        """Search for information about a query."""
        return f"Results for {query}"

    search_tool = FunctionTool.from_defaults(
        fn=search, name="search_tool", description="A tool for searching information"
    )

    # Test that explicit tool_choice overrides tool_required
    result = llm._prepare_chat_with_tools(
        tools=[search_tool], tool_required=True, tool_choice="none"
    )

    assert result["tool_choice"] == "none"  # Should be "none" not "required"
    assert len(result["tools"]) == 1
    assert result["tools"][0]["name"] == "search_tool"


def _make_fake_reasoning_response(reasoning_tokens: int = 321):
    """Build a fake Responses-API reply for a reasoning model that did not
    request a visible reasoning summary (the default), i.e. the
    ResponseReasoningItem has no content/summary -- exactly like a real
    default-settings call.
    """
    from types import SimpleNamespace

    reasoning_item = ResponseReasoningItem(
        id="rs_fake123",
        summary=[],
        type="reasoning",
        content=None,
    )
    usage = SimpleNamespace(
        input_tokens=10,
        output_tokens=50,
        total_tokens=60,
        output_tokens_details=SimpleNamespace(reasoning_tokens=reasoning_tokens),
    )
    return SimpleNamespace(id="resp_fake123", output=[reasoning_item], usage=usage)


def _make_fake_text_response():
    """A plain, non-reasoning response: a single assistant text message."""
    from types import SimpleNamespace

    message_item = ResponseOutputMessage(
        id="msg_fake123",
        content=[
            ResponseOutputText(annotations=[], text="hello there", type="output_text")
        ],
        role="assistant",
        status="completed",
        type="message",
    )
    usage = SimpleNamespace(
        input_tokens=5,
        output_tokens=5,
        total_tokens=10,
        output_tokens_details=SimpleNamespace(reasoning_tokens=0),
    )
    return SimpleNamespace(id="resp_fake456", output=[message_item], usage=usage)


def test_chat_sets_thinking_block_num_tokens_from_reasoning_tokens(
    default_responses_llm,
):
    """Regression: sync chat() populates ThinkingBlock.num_tokens from
    usage.output_tokens_details.reasoning_tokens.
    """
    llm = default_responses_llm
    llm._client.responses.create = MagicMock(
        return_value=_make_fake_reasoning_response(321)
    )

    result = llm.chat([ChatMessage(role=MessageRole.USER, content="hi")])

    thinking_blocks = [
        block for block in result.message.blocks if isinstance(block, ThinkingBlock)
    ]
    assert len(thinking_blocks) == 1
    assert thinking_blocks[0].num_tokens == 321


@pytest.mark.asyncio
async def test_achat_sets_thinking_block_num_tokens_from_reasoning_tokens(
    default_responses_llm,
):
    """achat() must set ThinkingBlock.num_tokens from
    usage.output_tokens_details.reasoning_tokens, matching sync chat().

    Before the fix, _achat() never touched ThinkingBlock.num_tokens, so this
    came back None even though the API billed and reported real reasoning
    tokens.
    """
    from unittest.mock import AsyncMock

    llm = default_responses_llm
    llm._aclient.responses.create = AsyncMock(
        return_value=_make_fake_reasoning_response(321)
    )

    result = await llm.achat([ChatMessage(role=MessageRole.USER, content="hi")])

    thinking_blocks = [
        block for block in result.message.blocks if isinstance(block, ThinkingBlock)
    ]
    assert len(thinking_blocks) == 1
    assert thinking_blocks[0].num_tokens == 321


def test_chat_non_reasoning_response_unaffected(default_responses_llm):
    """Regression: a plain text response through chat() is unaffected --
    no ThinkingBlock is created and no error is raised.
    """
    llm = default_responses_llm
    llm._client.responses.create = MagicMock(return_value=_make_fake_text_response())

    result = llm.chat([ChatMessage(role=MessageRole.USER, content="hi")])

    assert not any(isinstance(block, ThinkingBlock) for block in result.message.blocks)
    assert any(isinstance(block, TextBlock) for block in result.message.blocks)


@pytest.mark.asyncio
async def test_achat_non_reasoning_response_unaffected(default_responses_llm):
    """Regression: a plain text response through achat() is unaffected --
    no ThinkingBlock is created and no error is raised.
    """
    from unittest.mock import AsyncMock

    llm = default_responses_llm
    llm._aclient.responses.create = AsyncMock(return_value=_make_fake_text_response())

    result = await llm.achat([ChatMessage(role=MessageRole.USER, content="hi")])

    assert not any(isinstance(block, ThinkingBlock) for block in result.message.blocks)
    assert any(isinstance(block, TextBlock) for block in result.message.blocks)


@pytest.mark.asyncio
async def test_achat_forwards_store_to_message_dicts(default_responses_llm):
    """achat() must forward the configured `store` flag into
    to_openai_message_dicts(...), same as sync _chat(), so that prior
    ThinkingBlock reasoning items survive re-serialisation of multi-turn
    history when store=True.

    Before the fix, _achat() never passed `store=` at all, so
    to_openai_message_dicts always got its default (store=False)
    regardless of the caller's configured store.
    """
    from unittest.mock import AsyncMock

    llm = default_responses_llm
    llm.store = True
    llm._aclient.responses.create = AsyncMock(return_value=_make_fake_text_response())

    with patch(
        "llama_index.llms.openai.responses.to_openai_message_dicts"
    ) as mock_to_dicts:
        mock_to_dicts.return_value = []
        await llm.achat([ChatMessage(role=MessageRole.USER, content="hi")])

    assert mock_to_dicts.call_args.kwargs["store"] is True


@pytest.mark.skipif(SKIP_OPENAI_TESTS, reason="OpenAI API key not available")
def test_chat_with_api():
    """Test the chat method with real API call."""
    llm = OpenAIResponses(model="gpt-4o-mini")
    messages = [ChatMessage(role=MessageRole.USER, content="Say hello")]

    response = llm.chat(messages)
    assert response.message.role == MessageRole.ASSISTANT
    assert len(response.message.blocks) > 0


@pytest.mark.skipif(SKIP_OPENAI_TESTS, reason="OpenAI API key not available")
def test_complete_with_api():
    """Test the complete method with real API call."""
    llm = OpenAIResponses(model="gpt-4o-mini")

    response = llm.complete("Write a one-sentence summary of Python.")
    assert response.text is not None
    assert len(response.text) > 0


@pytest.mark.skipif(SKIP_OPENAI_TESTS, reason="OpenAI API key not available")
def test_stream_chat_with_api():
    """Test the stream_chat method with real API call."""
    llm = OpenAIResponses(model="gpt-4o-mini")
    messages = [ChatMessage(role=MessageRole.USER, content="Count to 3")]

    response_gen = llm.stream_chat(messages)
    responses = list(response_gen)

    assert len(responses) > 0
    assert all(r.message.role == MessageRole.ASSISTANT for r in responses)
    accumulated_content = "".join([r.delta for r in responses if r.delta is not None])
    assert len(accumulated_content) > 0, "Accumulated content should not be empty"


@pytest.mark.skipif(SKIP_OPENAI_TESTS, reason="OpenAI API key not available")
def test_stream_complete_with_api():
    """Test the stream_complete method with real API call."""
    llm = OpenAIResponses(model="gpt-4o-mini")

    response_gen = llm.stream_complete("Count to 3 briefly.")
    responses = list(response_gen)

    assert len(responses) > 0
    assert responses[-1].text is not None


@pytest.mark.skipif(SKIP_OPENAI_TESTS, reason="OpenAI API key not available")
@pytest.mark.asyncio
async def test_achat_with_api():
    """Test the async chat method with real API call."""
    llm = OpenAIResponses(model="gpt-4o-mini")
    messages = [ChatMessage(role=MessageRole.USER, content="Say hello")]

    response = await llm.achat(messages)
    assert response.message.role == MessageRole.ASSISTANT
    assert len(response.message.blocks) > 0


@pytest.mark.skipif(SKIP_OPENAI_TESTS, reason="OpenAI API key not available")
@pytest.mark.asyncio
async def test_acomplete_with_api():
    """Test the async complete method with real API call."""
    llm = OpenAIResponses(model="gpt-4o-mini")

    response = await llm.acomplete("Write a one-sentence summary of Python.")
    assert response.text is not None
    assert len(response.text) > 0


@pytest.mark.skipif(SKIP_OPENAI_TESTS, reason="OpenAI API key not available")
@pytest.mark.asyncio
async def test_astream_chat_with_api():
    """Test the async streaming chat method with real API call."""
    llm = OpenAIResponses(model="gpt-4o-mini")
    messages = [ChatMessage(role=MessageRole.USER, content="Count to 3")]

    response_gen = await llm.astream_chat(messages)
    responses = [resp async for resp in response_gen]

    assert len(responses) > 0
    assert all(r.message.role == MessageRole.ASSISTANT for r in responses)
    accumulated_content = "".join([r.delta for r in responses if r.delta is not None])
    assert len(accumulated_content) > 0, "Accumulated content should not be empty"


@pytest.mark.skipif(SKIP_OPENAI_TESTS, reason="OpenAI API key not available")
@pytest.mark.asyncio
async def test_astream_complete_with_api():
    """Test the async stream_complete method with real API call."""
    llm = OpenAIResponses(model="gpt-4o-mini")

    response_gen = await llm.astream_complete("Count to 3 briefly.")
    responses = [resp async for resp in response_gen]

    assert len(responses) > 0
    assert responses[-1].text is not None


def test_structured_predict_uses_responses_parse(default_responses_llm):
    """Test that structured_predict uses responses.parse with text_format for constrained decoding."""

    class Person(BaseModel):
        name: str = Field(description="The person's name")
        age: int = Field(description="The person's age")

    llm = default_responses_llm
    mock_response = MagicMock()
    mock_response.output_parsed = Person(name="Alice", age=25)
    llm._client.responses.parse = MagicMock(return_value=mock_response)

    result = llm.structured_predict(
        output_cls=Person,
        prompt=PromptTemplate(
            "Create a profile for a person named {name} who is {age} years old"
        ),
        name="Alice",
        age=25,
    )

    assert isinstance(result, Person)
    assert result.name == "Alice"
    assert result.age == 25

    call_kwargs = llm._client.responses.parse.call_args
    assert call_kwargs.kwargs["text_format"] is Person
    assert call_kwargs.kwargs["tool_choice"] == "none"
    assert call_kwargs.kwargs["model"] == "gpt-4o-mini"


def test_structured_predict_raises_on_none_output(default_responses_llm):
    """Test that structured_predict raises ValueError when output_parsed is None."""

    class Person(BaseModel):
        name: str = Field(description="The person's name")
        age: int = Field(description="The person's age")

    llm = default_responses_llm
    mock_response = MagicMock()
    mock_response.output_parsed = None
    llm._client.responses.parse = MagicMock(return_value=mock_response)

    with pytest.raises(ValueError, match="Failed to produce a structured response"):
        llm.structured_predict(
            output_cls=Person,
            prompt=PromptTemplate("Create a profile for a person"),
        )


@pytest.mark.asyncio
async def test_astructured_predict_uses_responses_parse(default_responses_llm):
    """Test that astructured_predict uses async responses.parse with text_format."""
    from unittest.mock import AsyncMock

    class Person(BaseModel):
        name: str = Field(description="The person's name")
        age: int = Field(description="The person's age")

    llm = default_responses_llm
    mock_response = MagicMock()
    mock_response.output_parsed = Person(name="Bob", age=30)
    llm._aclient.responses.parse = AsyncMock(return_value=mock_response)

    result = await llm.astructured_predict(
        output_cls=Person,
        prompt=PromptTemplate(
            "Create a profile for a person named {name} who is {age} years old"
        ),
        name="Bob",
        age=30,
    )

    assert isinstance(result, Person)
    assert result.name == "Bob"
    assert result.age == 30

    call_kwargs = llm._aclient.responses.parse.call_args
    assert call_kwargs.kwargs["text_format"] is Person
    assert call_kwargs.kwargs["tool_choice"] == "none"
    assert call_kwargs.kwargs["model"] == "gpt-4o-mini"


@pytest.mark.asyncio
async def test_astructured_predict_raises_on_none_output(default_responses_llm):
    """Test that astructured_predict raises ValueError when output_parsed is None."""
    from unittest.mock import AsyncMock

    class Person(BaseModel):
        name: str = Field(description="The person's name")
        age: int = Field(description="The person's age")

    llm = default_responses_llm
    mock_response = MagicMock()
    mock_response.output_parsed = None
    llm._aclient.responses.parse = AsyncMock(return_value=mock_response)

    with pytest.raises(ValueError, match="Failed to produce a structured response"):
        await llm.astructured_predict(
            output_cls=Person,
            prompt=PromptTemplate("Create a profile for a person"),
        )


def test_structured_predict_passes_llm_kwargs(default_responses_llm):
    """Test that structured_predict forwards llm_kwargs to responses.parse."""

    class Person(BaseModel):
        name: str = Field(description="The person's name")
        age: int = Field(description="The person's age")

    llm = default_responses_llm
    mock_response = MagicMock()
    mock_response.output_parsed = Person(name="Alice", age=25)
    llm._client.responses.parse = MagicMock(return_value=mock_response)

    llm.structured_predict(
        output_cls=Person,
        prompt=PromptTemplate("Create a profile for a person"),
        llm_kwargs={"temperature": 0.5},
    )

    call_kwargs = llm._client.responses.parse.call_args
    assert call_kwargs.kwargs["temperature"] == 0.5


@pytest.mark.skipif(SKIP_OPENAI_TESTS, reason="OpenAI API key not available")
def test_structured_prediction_with_api():
    """Test structured prediction with real API call."""

    class Person(BaseModel):
        name: str = Field(description="The person's name")
        age: int = Field(description="The person's age")

    llm = OpenAIResponses(model="gpt-4o-mini")
    result = llm.structured_predict(
        output_cls=Person,
        prompt=PromptTemplate(
            "Create a profile for a person named Alice who is 25 years old"
        ),
    )

    assert isinstance(result, Person)
    assert result.name == "Alice"
    assert result.age == 25


@pytest.mark.skipif(SKIP_OPENAI_TESTS, reason="OpenAI API key not available")
def test_chat_with_built_in_tools():
    """Test chat with built-in tools enabled."""
    llm = OpenAIResponses(model="gpt-4o-mini", built_in_tools=[{"type": "web_search"}])

    messages = [
        ChatMessage(
            role=MessageRole.USER, content="What is the current time in New York City?"
        )
    ]

    response = llm.chat(messages)

    # We can't assert exactly what will be returned, but we can check structure
    assert response.message.role == MessageRole.ASSISTANT
    assert len(response.message.blocks) > 0

    # Should contain built-in tool calls in the response
    assert "built_in_tool_calls" in response.additional_kwargs


@pytest.fixture()
def pdf_url() -> str:
    return "https://www.w3.org/WAI/ER/tests/xhtml/testfiles/resources/pdf/dummy.pdf"


@pytest.mark.skipif(SKIP_OPENAI_TESTS, reason="OpenAI API key not available")
def test_document_upload(tmp_path: Path, pdf_url: str) -> None:
    llm = OpenAIResponses(model="gpt-4.1")
    pdf_path = tmp_path / "test.pdf"
    pdf_content = httpx.get(pdf_url).content
    pdf_path.write_bytes(pdf_content)
    msg = ChatMessage(
        role=MessageRole.USER,
        blocks=[
            DocumentBlock(path=pdf_path),
            TextBlock(text="What does the document contain?"),
        ],
    )
    messages = [msg]
    response = llm.chat(messages)
    assert isinstance(response, ChatResponse)


def search(query: str) -> str:
    return f"Results for {query}"


search_tool = FunctionTool.from_defaults(fn=search)


@pytest.mark.skipif(SKIP_OPENAI_TESTS, reason="OpenAI API key not available")
def test_tool_required():
    llm = OpenAIResponses(model="gpt-4.1-mini")
    response = llm.chat_with_tools(
        user_msg="What is the capital of France?",
        tools=[search_tool],
        tool_required=True,
    )
    assert (
        len(
            [
                block
                for block in response.message.blocks
                if isinstance(block, ToolCallBlock)
            ]
        )
        == 1
    )


def test_messages_to_openai_responses_messages():
    messages = [
        ChatMessage(role=MessageRole.SYSTEM, content="You are a helpful assistant."),
        ChatMessage(role=MessageRole.USER, content="What is the capital of France?"),
        ChatMessage(
            role=MessageRole.ASSISTANT,
            blocks=[
                ToolCallBlock(
                    tool_call_id="1",
                    tool_name="get_capital_city_by_state",
                    tool_kwargs="{'state': 'France'}",
                )
            ],
        ),
        ChatMessage(role=MessageRole.ASSISTANT, content="Paris"),
        ChatMessage(role=MessageRole.USER, content="What is the capital of Germany?"),
        ChatMessage(
            role=MessageRole.ASSISTANT,
            blocks=[
                ToolCallBlock(
                    tool_call_id="2",
                    tool_name="get_capital_city_by_state",
                    tool_kwargs="{'state': 'Germany'}",
                )
            ],
        ),
        ChatMessage(
            role=MessageRole.ASSISTANT,
            blocks=[
                ThinkingBlock(
                    content="The user is asking a simple question related to the capital of Germany, I should answer it concisely",
                    additional_information={"id": "123456789"},
                ),
                TextBlock(text="Berlin"),
            ],
        ),
    ]
    openai_messages = to_openai_message_dicts(messages, is_responses_api=True)
    assert len(openai_messages) == 7
    assert openai_messages[0]["role"] == "developer"
    assert openai_messages[0]["content"] == "You are a helpful assistant."
    assert openai_messages[1]["role"] == "user"
    assert openai_messages[1]["content"] == "What is the capital of France?"
    assert openai_messages[2] == {
        "type": "function_call",
        "arguments": "{'state': 'France'}",
        "call_id": "1",
        "name": "get_capital_city_by_state",
    }
    assert openai_messages[3]["role"] == "assistant"
    assert openai_messages[3]["content"] == "Paris"
    assert openai_messages[4]["role"] == "user"
    assert openai_messages[4]["content"] == "What is the capital of Germany?"
    assert openai_messages[5] == {
        "type": "function_call",
        "arguments": "{'state': 'Germany'}",
        "call_id": "2",
        "name": "get_capital_city_by_state",
    }
    assert openai_messages[6]["role"] == "assistant"
    assert len(openai_messages[6]["content"]) == 1
    assert openai_messages[6]["content"][0]["text"] == messages[6].blocks[1].text


def test_messages_to_openai_responses_messages_with_store():
    messages = [
        ChatMessage(role=MessageRole.SYSTEM, content="You are a helpful assistant."),
        ChatMessage(role=MessageRole.USER, content="What is the capital of France?"),
        ChatMessage(
            role=MessageRole.ASSISTANT,
            blocks=[
                ToolCallBlock(
                    tool_call_id="1",
                    tool_name="get_capital_city_by_state",
                    tool_kwargs="{'state': 'France'}",
                )
            ],
        ),
        ChatMessage(role=MessageRole.ASSISTANT, content="Paris"),
        ChatMessage(role=MessageRole.USER, content="What is the capital of Germany?"),
        ChatMessage(
            role=MessageRole.ASSISTANT,
            blocks=[
                ToolCallBlock(
                    tool_call_id="2",
                    tool_name="get_capital_city_by_state",
                    tool_kwargs="{'state': 'Germany'}",
                )
            ],
        ),
        ChatMessage(
            role=MessageRole.ASSISTANT,
            blocks=[
                ThinkingBlock(
                    content="The user is asking a simple question related to the capital of Germany, I should answer it concisely",
                    additional_information={"id": "123456789"},
                ),
                TextBlock(text="Berlin"),
            ],
        ),
    ]

    openai_messages = to_openai_message_dicts(
        messages, is_responses_api=True, store=True
    )
    assert len(openai_messages) == 8
    assert openai_messages[0]["role"] == "developer"
    assert openai_messages[0]["content"] == "You are a helpful assistant."
    assert openai_messages[1]["role"] == "user"
    assert openai_messages[1]["content"] == "What is the capital of France?"
    assert openai_messages[2] == {
        "type": "function_call",
        "arguments": "{'state': 'France'}",
        "call_id": "1",
        "name": "get_capital_city_by_state",
    }
    assert openai_messages[3]["role"] == "assistant"
    assert openai_messages[3]["content"] == "Paris"
    assert openai_messages[4]["role"] == "user"
    assert openai_messages[4]["content"] == "What is the capital of Germany?"
    assert openai_messages[5] == {
        "type": "function_call",
        "arguments": "{'state': 'Germany'}",
        "call_id": "2",
        "name": "get_capital_city_by_state",
    }

    assert openai_messages[6]["type"] == "reasoning"
    assert (
        openai_messages[6]["id"] == messages[6].blocks[0].additional_information["id"]
    )
    assert openai_messages[6]["summary"][0]["text"] == messages[6].blocks[0].content

    assert openai_messages[7]["role"] == "assistant"
    assert len(openai_messages[7]["content"]) == 1
    assert openai_messages[7]["content"][0]["text"] == messages[6].blocks[1].text


@pytest.fixture()
def response_output() -> List[ResponseOutputItem]:
    return [
        ResponseReasoningItem(
            id="1",
            summary=[],
            type="reasoning",
            content=[
                Content(text="hello world", type="reasoning_text"),
                Content(text="this is a test", type="reasoning_text"),
            ],
            encrypted_content=None,
            status=None,
        ),
        ResponseReasoningItem(
            id="1",
            summary=[],
            type="reasoning",
            content=[Content(text="another test", type="reasoning_text")],
            encrypted_content=None,
            status=None,
        ),
        ResponseReasoningItem(
            id="1",
            summary=[Summary(text="hello", type="summary_text")],
            type="reasoning",
            content=[Content(text="another test", type="reasoning_text")],
            encrypted_content=None,
            status=None,
        ),
        ResponseReasoningItem(
            id="1",
            summary=[
                Summary(text="hello", type="summary_text"),
                Summary(text="world", type="summary_text"),
            ],
            type="reasoning",
            content=None,
            encrypted_content=None,
            status=None,
        ),
        ResponseFunctionToolCall(
            arguments="{'hello': 'world'}",
            call_id="1",
            name="test",
            type="function_call",
            status="completed",
        ),
        ResponseOutputMessage(
            id="1",
            content=[
                ResponseOutputText(annotations=[], text="hey there", type="output_text")
            ],
            role="assistant",
            status="completed",
            type="message",
        ),
    ]


class OpenAIResponsesMock(OpenAIResponses):
    def __init__(self):
        pass


def test__parse_response_output(response_output: List[ResponseOutputItem]):
    result = OpenAIResponsesMock()._parse_response_output(output=response_output)
    assert (
        len(
            [
                block
                for block in result.message.blocks
                if isinstance(block, ThinkingBlock)
            ]
        )
        == 4
    )
    assert (
        len([block for block in result.message.blocks if isinstance(block, TextBlock)])
        == 1
    )
    assert (
        len(
            [
                block
                for block in result.message.blocks
                if isinstance(block, ToolCallBlock)
            ]
        )
        == 1
    )
    tool_call = [
        block for block in result.message.blocks if isinstance(block, ToolCallBlock)
    ][0]
    assert tool_call.tool_call_id == "1"
    assert tool_call.tool_name == "test"
    assert tool_call.tool_kwargs == "{'hello': 'world'}"
    assert [
        block for block in result.message.blocks if isinstance(block, ThinkingBlock)
    ][0].content == "hello world\nthis is a test"
    assert [
        block for block in result.message.blocks if isinstance(block, ThinkingBlock)
    ][1].content == "another test"
    assert [
        block for block in result.message.blocks if isinstance(block, ThinkingBlock)
    ][2].content == "another test\nhello"
    assert [
        block for block in result.message.blocks if isinstance(block, ThinkingBlock)
    ][3].content == "hello\nworld"

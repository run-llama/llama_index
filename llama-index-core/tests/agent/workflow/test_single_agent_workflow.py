from typing import List

import pytest

from llama_index.core.agent.workflow import FunctionAgent, ReActAgent, AgentInput
from llama_index.core.agent.workflow.base_agent import _build_retry_input
from llama_index.core.base.llms.types import (
    ChatMessage,
    ImageBlock,
    MessageRole,
    TextBlock,
)
from llama_index.core.llms.mock import MockFunctionCallingLLM
from llama_index.core.llms.llm import ToolSelection
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.tools import FunctionTool
from llama_index.core.workflow.errors import WorkflowRuntimeError


def _response_generator_from_list(responses: List[ChatMessage]):
    """Helper to create a response generator from a list of responses."""
    index = 0

    def generator(messages: List[ChatMessage], **kwargs) -> ChatMessage:
        nonlocal index
        if not responses:
            return ChatMessage(role=MessageRole.ASSISTANT, content=None)
        msg = responses[index]
        index = (index + 1) % len(responses)
        return msg

    return generator


@pytest.fixture()
def function_agent():
    return FunctionAgent(
        name="retriever",
        description="Manages data retrieval",
        system_prompt="You are a retrieval assistant.",
        llm=MockFunctionCallingLLM(
            response_generator=_response_generator_from_list(
                [
                    ChatMessage(
                        role=MessageRole.ASSISTANT,
                        content="Success with the FunctionAgent",
                    )
                ]
            )
        ),
    )


def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


def subtract(a: int, b: int) -> int:
    """Subtract two numbers."""
    return a - b


@pytest.fixture()
def calculator_agent():
    return ReActAgent(
        name="calculator",
        description="Performs basic arithmetic operations",
        system_prompt="You are a calculator assistant.",
        tools=[
            FunctionTool.from_defaults(fn=add),
            FunctionTool.from_defaults(fn=subtract),
        ],
        llm=MockFunctionCallingLLM(
            response_generator=_response_generator_from_list(
                [
                    ChatMessage(
                        role=MessageRole.ASSISTANT,
                        content='Thought: I need to add these numbers\nAction: add\nAction Input: {"a": 5, "b": 3}\n',
                    ),
                    ChatMessage(
                        role=MessageRole.ASSISTANT,
                        content=r"Thought: The result is 8\Answer: The sum is 8",
                    ),
                ]
            )
        ),
    )


@pytest.fixture()
def retry_calculator_agent():
    return ReActAgent(
        name="calculator",
        description="Performs basic arithmetic operations",
        system_prompt="You are a calculator assistant.",
        tools=[
            FunctionTool.from_defaults(fn=add),
            FunctionTool.from_defaults(fn=subtract),
        ],
        llm=MockFunctionCallingLLM(
            response_generator=_response_generator_from_list(
                [
                    ChatMessage(
                        role=MessageRole.ASSISTANT,
                        content='Thought: I need to add these numbers\nAction: add\n{"a": 5 "b": 3}\n',
                    ),
                    ChatMessage(
                        role=MessageRole.ASSISTANT,
                        content='Thought: I need to add these numbers\nAction: add\nAction Input: {"a": 5, "b": 3}\n',
                    ),
                    ChatMessage(
                        role=MessageRole.ASSISTANT,
                        content=r"Thought: The result is 8\nAnswer: The sum is 8",
                    ),
                ]
            )
        ),
    )


@pytest.fixture()
def retry_empty_calculator_agent():
    return ReActAgent(
        name="calculator",
        description="Performs basic arithmetic operations",
        system_prompt="You are a calculator assistant.",
        tools=[
            FunctionTool.from_defaults(fn=add),
            FunctionTool.from_defaults(fn=subtract),
        ],
        llm=MockFunctionCallingLLM(
            response_generator=_response_generator_from_list(
                [
                    ChatMessage(
                        role=MessageRole.ASSISTANT,
                        content="",
                    ),
                    ChatMessage(
                        role=MessageRole.ASSISTANT,
                        content='Thought: I need to add these numbers\nAction: add\nAction Input: {"a": 7, "b": 23}\n',
                    ),
                    ChatMessage(
                        role=MessageRole.ASSISTANT,
                        content=r"Thought: The result is 30\nAnswer: The sum is 30",
                    ),
                ]
            )
        ),
    )


@pytest.mark.asyncio
async def test_empty_calculator_agent(retry_empty_calculator_agent):
    """Test agent for empty messages"""
    memory = ChatMemoryBuffer.from_defaults()
    handler = retry_empty_calculator_agent.run(
        user_msg="Can you add 7 and 23?", memory=memory
    )
    contains_error_message = False
    async for event in handler.stream_events():
        if isinstance(event, AgentInput):
            if "FAILURE: Your previous response was empty" in event.input[-1].content:
                contains_error_message = True

    assert contains_error_message

    response = await handler

    assert "30" in str(response.response)


@pytest.mark.asyncio
async def test_single_function_agent(function_agent):
    """Test single agent with state management."""
    handler = function_agent.run(user_msg="test")
    async for _ in handler.stream_events():
        pass

    response = await handler
    assert "Success with the FunctionAgent" in str(response.response)


@pytest.mark.asyncio
async def test_function_agent_streams_empty_tool_arguments() -> None:
    async def run_agent(streaming: bool) -> str:
        call_count = 0

        def empty_tool() -> str:
            nonlocal call_count
            call_count += 1
            return "empty tool result"

        responses = [
            ChatMessage(
                role=MessageRole.ASSISTANT,
                content="calling empty tool",
                additional_kwargs={
                    "tool_calls": [
                        ToolSelection(
                            tool_id="empty-call", tool_name="empty_tool", tool_kwargs={}
                        )
                    ]
                },
            ),
            ChatMessage(role=MessageRole.ASSISTANT, content="finished"),
        ]
        agent = FunctionAgent(
            name="agent",
            description="test",
            tools=[empty_tool],
            llm=MockFunctionCallingLLM(
                response_generator=_response_generator_from_list(responses)
            ),
            streaming=streaming,
        )

        handler = agent.run(user_msg="Run the empty tool")
        async for _ in handler.stream_events():
            pass
        response = await handler

        assert call_count == 1
        return response.response.content or ""

    streamed_response = await run_agent(streaming=True)
    assert streamed_response == "finished"
    assert streamed_response == await run_agent(streaming=False)


@pytest.mark.asyncio
async def test_single_react_agent(calculator_agent):
    """Verify execution of basic ReAct single agent."""
    memory = ChatMemoryBuffer.from_defaults()
    handler = calculator_agent.run(user_msg="Can you add 5 and 3?", memory=memory)

    events = []
    async for event in handler.stream_events():
        events.append(event)

    response = await handler

    assert "8" in str(response.response)


@pytest.mark.asyncio
async def test_single_react_agent_retry(retry_calculator_agent):
    """Verify execution of basic ReAct single agent with retry due to a output parsing error."""
    memory = ChatMemoryBuffer.from_defaults()
    handler = retry_calculator_agent.run(user_msg="Can you add 5 and 3?", memory=memory)

    events = []
    contains_error_message = False
    async for event in handler.stream_events():
        events.append(event)
        if isinstance(event, AgentInput):
            if "Error while parsing the output" in event.input[-1].content:
                contains_error_message = True

    assert contains_error_message

    response = await handler

    assert "8" in str(response.response)


@pytest.mark.asyncio
async def test_max_iterations():
    """Test max iterations."""

    def random_tool() -> str:
        return "random"

    agent = FunctionAgent(
        name="agent",
        description="test",
        tools=[random_tool],
        llm=MockFunctionCallingLLM(
            response_generator=_response_generator_from_list(
                [
                    ChatMessage(
                        role=MessageRole.ASSISTANT,
                        content="handing off",
                        additional_kwargs={
                            "tool_calls": [
                                ToolSelection(
                                    tool_id="one",
                                    tool_name="random_tool",
                                    tool_kwargs={},
                                )
                            ]
                        },
                    ),
                ]
                * 100
            )
        ),
    )

    # Default max iterations is 20
    with pytest.raises(WorkflowRuntimeError, match="Either something went wrong"):
        _ = await agent.run(user_msg="test")

    # Set max iterations to 101 to avoid error
    _ = agent.run(user_msg="test", max_iterations=101)


@pytest.mark.asyncio
async def test_early_stopping_method_generate():
    """Test early_stopping_method='generate' produces a final response instead of raising error."""

    def random_tool() -> str:
        return "random"

    # Create responses: first N-1 will trigger tool calls, last one is the early stopping response
    tool_call_response = ChatMessage(
        role=MessageRole.ASSISTANT,
        content="calling tool",
        additional_kwargs={
            "tool_calls": [
                ToolSelection(
                    tool_id="one",
                    tool_name="random_tool",
                    tool_kwargs={},
                )
            ]
        },
    )
    final_response = ChatMessage(
        role=MessageRole.ASSISTANT,
        content="Here is my final summary based on the information gathered.",
    )

    agent = FunctionAgent(
        name="agent",
        description="test",
        tools=[random_tool],
        llm=MockFunctionCallingLLM(
            response_generator=_response_generator_from_list(
                [tool_call_response] * 5 + [final_response]
            )
        ),
        early_stopping_method="generate",
    )

    # With early_stopping_method="generate", should NOT raise error
    handler = agent.run(user_msg="test", max_iterations=5)
    async for _ in handler.stream_events():
        pass

    response = await handler
    assert response is not None
    assert (
        "final summary" in str(response.response).lower()
        or response.response is not None
    )


@pytest.mark.asyncio
async def test_early_stopping_method_force():
    """Test early_stopping_method='force' (default) raises error on max iterations."""

    def random_tool() -> str:
        return "random"

    agent = FunctionAgent(
        name="agent",
        description="test",
        tools=[random_tool],
        llm=MockFunctionCallingLLM(
            response_generator=_response_generator_from_list(
                [
                    ChatMessage(
                        role=MessageRole.ASSISTANT,
                        content="calling tool",
                        additional_kwargs={
                            "tool_calls": [
                                ToolSelection(
                                    tool_id="one",
                                    tool_name="random_tool",
                                    tool_kwargs={},
                                )
                            ]
                        },
                    ),
                ]
                * 100
            )
        ),
        early_stopping_method="force",  # Default, but explicit for clarity
    )

    # With early_stopping_method="force", should raise error
    with pytest.raises(WorkflowRuntimeError, match="early_stopping_method='generate'"):
        _ = await agent.run(user_msg="test", max_iterations=5)


@pytest.mark.asyncio
async def test_early_stopping_method_override_in_run():
    """Test early_stopping_method can be overridden in run()."""

    def random_tool() -> str:
        return "random"

    tool_call_response = ChatMessage(
        role=MessageRole.ASSISTANT,
        content="calling tool",
        additional_kwargs={
            "tool_calls": [
                ToolSelection(
                    tool_id="one",
                    tool_name="random_tool",
                    tool_kwargs={},
                )
            ]
        },
    )
    final_response = ChatMessage(
        role=MessageRole.ASSISTANT,
        content="Final response after early stopping.",
    )

    # Agent defaults to "force"
    agent = FunctionAgent(
        name="agent",
        description="test",
        tools=[random_tool],
        llm=MockFunctionCallingLLM(
            response_generator=_response_generator_from_list(
                [tool_call_response] * 5 + [final_response]
            )
        ),
        early_stopping_method="force",
    )

    # Override to "generate" in run()
    handler = agent.run(
        user_msg="test",
        max_iterations=5,
        early_stopping_method="generate",
    )
    async for _ in handler.stream_events():
        pass

    response = await handler
    assert response is not None


@pytest.mark.asyncio
async def test_function_agent_with_mock_function_calling_llm():
    """Test that FunctionAgent works with MockFunctionCallingLLM."""

    def multiply(a: int, b: int) -> int:
        """Multiply two numbers."""
        return a * b

    # Create a MockFunctionCallingLLM that will return a simple response
    llm = MockFunctionCallingLLM(max_tokens=200)

    agent = FunctionAgent(
        name="test_agent",
        description="A test agent",
        system_prompt="You are a helpful assistant.",
        tools=[FunctionTool.from_defaults(fn=multiply)],
        llm=llm,
    )

    memory = ChatMemoryBuffer.from_defaults()
    handler = agent.run(user_msg="Hello, can you help me?", memory=memory)

    events = []
    async for event in handler.stream_events():
        events.append(event)

    response = await handler

    # Verify the agent ran successfully with MockFunctionCallingLLM
    assert response.response is not None
    # Verify that we got some events during execution
    assert len(events) > 0


@pytest.mark.asyncio
async def test_function_agent_with_context_and_chat_message():
    """Test FunctionAgent with explicit Context and ChatMessage input following the full adoption pattern."""
    from llama_index.core.llms import TextBlock
    from llama_index.core.workflow import Context

    AGENT_SYSTEM_PROMPT = (
        "You are a mathematical assistant that helps with calculations."
    )

    def noop() -> str:
        """A no-op function for testing."""
        return "noop executed"

    # Use an echo response generator that ignores tools
    def echo_generator(messages, **kwargs):
        if not messages:
            return ChatMessage(role=MessageRole.ASSISTANT, content="<empty>")
        content = "".join(
            block.text for block in messages[-1].blocks if isinstance(block, TextBlock)
        )
        return ChatMessage(role=MessageRole.ASSISTANT, content=content or "<empty>")

    # Step 1: Construct FunctionAgent
    llm = MockFunctionCallingLLM(response_generator=echo_generator)
    function_tools = [FunctionTool.from_defaults(fn=noop)]
    constructor_kwargs = {
        "llm": llm,
        "tools": function_tools,
        "system_prompt": AGENT_SYSTEM_PROMPT,
    }
    # Perhaps additional kwargs mutations would go here.
    agent = FunctionAgent(**constructor_kwargs)

    # Step 2: Construct context
    ctx = Context(agent)

    # Step 3: Construct user message as ChatMessage
    user_message = ChatMessage(
        role=MessageRole.USER,
        blocks=[
            TextBlock(text="Can you help me with a calculation?"),
            TextBlock(text="It's one plus one."),
        ],
    )

    # Step 4: Trigger agent run with ctx
    handler = agent.run(
        user_msg=user_message,
        ctx=ctx,
    )

    # Step 5: Await response
    response = await handler

    # Verify the response contains meaningful content
    assert response is not None
    # The response should not just be the system prompt
    assert response != AGENT_SYSTEM_PROMPT
    # Verify we got a proper response from the LLM
    assert len(str(response)) > 0
    # Verify that both TextBlock contents from the user message are in the response
    response_str = str(response)
    assert "Can you help me with a calculation?" in response_str
    assert "It's one plus one." in response_str


@pytest.mark.asyncio
async def test_run_id_passthrough(function_agent: FunctionAgent) -> None:
    """Test that run_id kwarg is forwarded to the WorkflowHandler."""
    custom_run_id = "test-run-id-12345"
    handler = function_agent.run(user_msg="hello", run_id=custom_run_id)
    assert handler.run_id == custom_run_id
    handler.cancel()


@pytest.mark.asyncio
async def test_run_id_default(function_agent: FunctionAgent) -> None:
    """Test that omitting run_id still generates one automatically."""
    handler = function_agent.run(user_msg="hello")
    assert handler.run_id is not None
    assert isinstance(handler.run_id, str)
    handler.cancel()


@pytest.mark.asyncio
async def test_react_agent_retry_does_not_duplicate_user_message():
    """After an output parsing error, the retry must send the user message once."""
    responses = [
        'Thought: I need to add these numbers\nAction: add\n{"a": 5 "b": 3}\n',
        "Thought: The result is 8\nAnswer: The sum is 8",
    ]
    llm_inputs: List[List[ChatMessage]] = []

    def generator(messages: List[ChatMessage], **kwargs) -> ChatMessage:
        llm_inputs.append(list(messages))
        return ChatMessage(
            role=MessageRole.ASSISTANT, content=responses[len(llm_inputs) - 1]
        )

    agent = ReActAgent(
        name="calculator",
        description="Performs basic arithmetic operations",
        tools=[FunctionTool.from_defaults(fn=add)],
        llm=MockFunctionCallingLLM(response_generator=generator),
    )

    response = await agent.run(
        user_msg="Can you add 5 and 3?", memory=ChatMemoryBuffer.from_defaults()
    )

    assert "8" in str(response.response)
    assert len(llm_inputs) == 2
    retry_user_messages = [
        m.content
        for m in llm_inputs[1]
        if m.role == MessageRole.USER and m.content == "Can you add 5 and 3?"
    ]
    assert len(retry_user_messages) == 1
    assert "Error while parsing the output" in llm_inputs[1][-1].content


class _StubStore:
    def __init__(self, values: dict) -> None:
        self._values = values

    async def get(self, key: str, default=None):
        return self._values.get(key, default)


class _StubContext:
    def __init__(self, values: dict) -> None:
        self.store = _StubStore(values)


_RETRY_MSG = ChatMessage(
    role=MessageRole.USER, content="Error while parsing the output"
)


def _user_texts(messages: List[ChatMessage]) -> List[str]:
    return [m.content for m in messages if m.role == MessageRole.USER]


@pytest.mark.asyncio
async def test_retry_input_readds_current_message_trimmed_behind_earlier_turns():
    """Earlier turns are in memory but this run's message was trimmed away."""
    history = [
        ChatMessage(role=MessageRole.USER, content="What is 2 + 2?"),
        ChatMessage(role=MessageRole.ASSISTANT, content="4"),
    ]
    ctx = _StubContext({"user_msg_str": "Can you add 5 and 3?"})

    retry_input = await _build_retry_input(ctx, history, [_RETRY_MSG])

    assert retry_input[:2] == history
    assert retry_input[2].role == MessageRole.USER
    assert retry_input[2].content == "Can you add 5 and 3?"
    assert retry_input[-1] is _RETRY_MSG


@pytest.mark.asyncio
async def test_retry_input_readds_current_message_when_memory_has_no_user_message():
    history = [ChatMessage(role=MessageRole.SYSTEM, content="You are helpful.")]
    ctx = _StubContext({"user_msg_str": "Can you add 5 and 3?"})

    retry_input = await _build_retry_input(ctx, history, [_RETRY_MSG])

    assert _user_texts(retry_input) == [
        "Can you add 5 and 3?",
        "Error while parsing the output",
    ]


@pytest.mark.asyncio
async def test_retry_input_keeps_memory_copy_with_prepended_memory_blocks():
    """Memory with InsertMethod.USER prepends block content to the user message."""
    current = ChatMessage(
        role=MessageRole.USER,
        blocks=[
            TextBlock(text="<memory>user likes math</memory>"),
            TextBlock(text="Can you add 5 and 3?"),
        ],
    )
    ctx = _StubContext({"user_msg_str": "Can you add 5 and 3?"})

    retry_input = await _build_retry_input(ctx, [current], [_RETRY_MSG])

    assert retry_input == [current, _RETRY_MSG]


@pytest.mark.asyncio
async def test_retry_input_keeps_multimodal_memory_copy():
    current = ChatMessage(
        role=MessageRole.USER,
        blocks=[
            ImageBlock(url="https://example.com/sum.png"),
            TextBlock(text="Can you add these numbers?"),
        ],
    )
    ctx = _StubContext({"user_msg_str": "Can you add these numbers?"})

    retry_input = await _build_retry_input(ctx, [current], [_RETRY_MSG])

    assert retry_input == [current, _RETRY_MSG]


@pytest.mark.asyncio
async def test_retry_input_without_stored_user_message():
    history = [ChatMessage(role=MessageRole.ASSISTANT, content="Hi")]

    retry_input = await _build_retry_input(_StubContext({}), history, [_RETRY_MSG])

    assert retry_input == [*history, _RETRY_MSG]

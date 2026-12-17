"""Regression tests for chat-history string formatting."""

from llama_index.core.base.llms.generic_utils import (
    messages_to_history_str,
    messages_to_prompt,
)
from llama_index.core.base.llms.types import ChatMessage, MessageRole, ToolCallBlock


def _tool_only_message() -> ChatMessage:
    return ChatMessage(
        role=MessageRole.ASSISTANT,
        blocks=[
            ToolCallBlock(
                tool_call_id="c1",
                tool_name="get_weather",
                tool_kwargs={"city": "Paris"},
            )
        ],
    )


def test_messages_to_history_str_omits_literal_none_for_empty_content() -> None:
    """A tool-call turn has no text; the history string must not say None."""
    history = messages_to_history_str(
        [
            ChatMessage(role=MessageRole.USER, content="Weather in Paris?"),
            _tool_only_message(),
        ]
    )

    assert history == "user: Weather in Paris?\nassistant: "
    assert "None" not in history


def test_messages_to_prompt_omits_literal_none_for_empty_content() -> None:
    """Completion prompts built from the same messages must not say None."""
    prompt = messages_to_prompt([_tool_only_message()])

    assert prompt == "assistant: \nassistant: "
    assert "None" not in prompt


def test_messages_to_history_str_keeps_falsy_text() -> None:
    """A real text value of '0' is content, not a missing message."""
    history = messages_to_history_str([ChatMessage(role=MessageRole.USER, content="0")])

    assert history == "user: 0"

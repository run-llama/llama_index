from typing import List, Optional, Sequence

from llama_index.core.agent.react.formatter import ReActChatFormatter
from llama_index.core.agent.react.prompts import CONTEXT_REACT_CHAT_SYSTEM_HEADER
from llama_index.core.agent.react.types import (
    BaseReasoningStep,
)
from llama_index.core.base.llms.types import ChatMessage
from llama_index.core.llms import MessageRole
from llama_index.core.tools import BaseTool


class MockReActChatFormatter(ReActChatFormatter):
    def format(
        self,
        tools: Sequence[BaseTool],
        chat_history: List[ChatMessage],
        current_reasoning: Optional[List[BaseReasoningStep]] = None,
    ) -> List[ChatMessage]:
        return [ChatMessage(role=MessageRole.SYSTEM, content="mock data!")]


def test_inheritance_react_chat_formatter():
    formatter_from_defaults = MockReActChatFormatter.from_defaults()
    format_default_message = formatter_from_defaults.format([], [])
    assert format_default_message[0].content == "mock data!"

    formatter_from_context = MockReActChatFormatter.from_context("mock context!")
    format_context_message = formatter_from_context.format([], [])
    assert format_context_message[0].content == "mock data!"


def test_react_chat_formatter_empty_context_with_context_placeholder():
    formatter = ReActChatFormatter(system_header=CONTEXT_REACT_CHAT_SYSTEM_HEADER)
    messages = formatter.format([], [])
    assert len(messages) == 1
    assert messages[0].role == MessageRole.SYSTEM
    assert "{context}" not in (messages[0].content or "")

    formatter_empty = ReActChatFormatter.from_context("")
    messages_empty = formatter_empty.format([], [])
    assert len(messages_empty) == 1
    assert messages_empty[0].role == MessageRole.SYSTEM
    assert "{context}" not in (messages_empty[0].content or "")


def test_react_chat_formatter_default_header_without_context_placeholder():
    formatter = ReActChatFormatter.from_defaults()
    messages = formatter.format([], [])
    assert len(messages) == 1
    assert messages[0].role == MessageRole.SYSTEM

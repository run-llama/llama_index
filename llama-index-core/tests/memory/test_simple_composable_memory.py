from typing import Any, List, Optional

from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.core.bridge.pydantic import Field
from llama_index.core.memory.simple_composable_memory import (
    DEFAULT_INTRO_HISTORY_MESSAGE,
    SimpleComposableMemory,
)
from llama_index.core.memory.types import BaseMemory


class _ListBackedMemory(BaseMemory):
    """Minimal in-memory BaseMemory that returns its internal list directly."""

    messages: List[ChatMessage] = Field(default_factory=list)

    @classmethod
    def class_name(cls) -> str:
        return "_ListBackedMemory"

    @classmethod
    def from_defaults(cls, **kwargs: Any) -> "_ListBackedMemory":
        return cls(**kwargs)

    def get(self, input: Optional[str] = None, **kwargs: Any) -> List[ChatMessage]:
        return self.messages

    def get_all(self) -> List[ChatMessage]:
        return self.messages

    def put(self, message: ChatMessage) -> None:
        self.messages.append(message)

    def set(self, messages: List[ChatMessage]) -> None:
        self.messages = list(messages)

    def reset(self) -> None:
        self.messages = []


def test_compose_does_not_mutate_primary_memory_list() -> None:
    """Composing secondary memories must not mutate the list returned by primary_memory.get()."""
    primary = _ListBackedMemory(
        messages=[ChatMessage(role=MessageRole.USER, content="current question")]
    )
    secondary = _ListBackedMemory(
        messages=[ChatMessage(role=MessageRole.USER, content="recalled fact")]
    )
    composable = SimpleComposableMemory(
        primary_memory=primary,
        secondary_memory_sources=[secondary],
    )

    composed = composable.get("current question")
    assert len(composed) == 2
    assert composed[0].role == MessageRole.SYSTEM
    assert DEFAULT_INTRO_HISTORY_MESSAGE in (composed[0].content or "")
    # Primary memory's backing list must remain untouched.
    assert len(primary.messages) == 1
    assert primary.messages[0].role == MessageRole.USER
    assert primary.messages[0].content == "current question"


def test_compose_handles_system_message_with_none_content() -> None:
    """A leading system message with content=None must not raise AssertionError."""
    primary = _ListBackedMemory(
        messages=[
            ChatMessage(role=MessageRole.SYSTEM, content=None),
            ChatMessage(role=MessageRole.USER, content="current question"),
        ]
    )
    secondary = _ListBackedMemory(
        messages=[ChatMessage(role=MessageRole.USER, content="recalled fact")]
    )
    composable = SimpleComposableMemory(
        primary_memory=primary,
        secondary_memory_sources=[secondary],
    )

    composed = composable.get("current question")
    assert len(composed) == 2
    assert composed[0].role == MessageRole.SYSTEM
    assert "recalled fact" in (composed[0].content or "")
    assert primary.messages[0].content is None

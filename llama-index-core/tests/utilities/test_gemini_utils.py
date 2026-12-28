from llama_index.core.base.llms.types import (
    ChatMessage,
    MessageRole,
    TextBlock,
)
from llama_index.core.utilities.gemini_utils import merge_neighboring_same_role_messages


def _message(role: MessageRole, *texts: str) -> ChatMessage:
    return ChatMessage(role=role, blocks=[TextBlock(text=text) for text in texts])


def test_merge_neighboring_same_role_messages() -> None:
    messages = [
        _message(MessageRole.USER, "a"),
        _message(MessageRole.USER, "b"),
        _message(MessageRole.ASSISTANT, "c"),
    ]

    merged = merge_neighboring_same_role_messages(messages)

    assert [m.role for m in merged] == [MessageRole.USER, MessageRole.MODEL]
    assert [b.text for b in merged[0].blocks] == ["a", "b"]
    assert [b.text for b in merged[1].blocks] == ["c"]


def test_merge_neighboring_same_role_messages_does_not_mutate_input() -> None:
    messages = [
        _message(MessageRole.USER, "a"),
        _message(MessageRole.USER, "b"),
        _message(MessageRole.ASSISTANT, "c"),
    ]

    merged = merge_neighboring_same_role_messages(messages)

    # The caller's messages must be left untouched.
    assert [[b.text for b in m.blocks] for m in messages] == [["a"], ["b"], ["c"]]
    # The merged message must not alias the caller's list.
    assert merged[0].blocks is not messages[0].blocks

    # Merging the same input again must give the same result.
    again = merge_neighboring_same_role_messages(messages)
    assert [[b.text for b in m.blocks] for m in again] == [["a", "b"], ["c"]]

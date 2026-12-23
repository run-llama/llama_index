from llama_index.core.base.llms.types import ChatMessage, MessageRole, TextBlock
from llama_index.core.utilities.gemini_utils import (
    merge_neighboring_same_role_messages,
)


def _texts(message: ChatMessage) -> list[str]:
    return [block.text for block in message.blocks if isinstance(block, TextBlock)]


def test_merge_neighboring_same_role_messages() -> None:
    messages = [
        ChatMessage(role=MessageRole.USER, blocks=[TextBlock(text="a")]),
        ChatMessage(role=MessageRole.USER, blocks=[TextBlock(text="b")]),
        ChatMessage(role=MessageRole.ASSISTANT, blocks=[TextBlock(text="c")]),
    ]

    merged = merge_neighboring_same_role_messages(messages)

    assert [message.role for message in merged] == [
        MessageRole.USER,
        MessageRole.MODEL,
    ]
    assert [_texts(message) for message in merged] == [["a", "b"], ["c"]]


def test_merge_does_not_mutate_caller_messages() -> None:
    messages = [
        ChatMessage(role=MessageRole.USER, blocks=[TextBlock(text="a")]),
        ChatMessage(role=MessageRole.USER, blocks=[TextBlock(text="b")]),
        ChatMessage(role=MessageRole.ASSISTANT, blocks=[TextBlock(text="c")]),
    ]

    merge_neighboring_same_role_messages(messages)

    assert [_texts(message) for message in messages] == [["a"], ["b"], ["c"]]

    # Merging the same input again gives the same result, with no
    # blocks duplicated by the first call.
    merged = merge_neighboring_same_role_messages(messages)
    assert [_texts(message) for message in merged] == [["a", "b"], ["c"]]
    assert [_texts(message) for message in messages] == [["a"], ["b"], ["c"]]

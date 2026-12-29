from typing import List

from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core.memory import ChatMemoryBuffer, Memory


def _word_tokenizer(text: str) -> List[str]:
    """Offline deterministic tokenizer for regression tests."""
    return text.split()


def _shared_prefix_len(prev: List[ChatMessage], curr: List[ChatMessage]) -> int:
    count = 0
    for a, b in zip(prev, curr):
        if a.role == b.role and a.content == b.content:
            count += 1
        else:
            break
    return count


def _make_turn_messages(turn: int, words_per_msg: int = 10) -> List[ChatMessage]:
    return [
        ChatMessage(
            role=MessageRole.USER,
            content=f"q{turn} " + " ".join(f"u{i}" for i in range(words_per_msg - 1)),
        ),
        ChatMessage(
            role=MessageRole.ASSISTANT,
            content=f"a{turn} " + " ".join(f"r{i}" for i in range(words_per_msg - 1)),
        ),
    ]


def test_chat_memory_buffer_shifts_prefix_every_turn_when_full() -> None:
    """Once full, ChatMemoryBuffer drops the oldest turn on every subsequent turn."""
    buffer = ChatMemoryBuffer.from_defaults(
        token_limit=100,
        tokenizer_fn=_word_tokenizer,
    )

    snapshots: List[List[ChatMessage]] = []
    for turn in range(12):
        for msg in _make_turn_messages(turn):
            buffer.put(msg)
        snapshots.append(buffer.get())

    # After turn 4 (5 turns * 20 tokens = 100 tokens), every new turn exceeds the limit
    # and shifts history[0], leaving zero shared prefix messages with the prior turn.
    shared_after_full = [
        _shared_prefix_len(snapshots[i - 1], snapshots[i])
        for i in range(5, len(snapshots))
    ]
    assert shared_after_full
    assert all(shared == 0 for shared in shared_after_full)


def test_memory_block_flush_preserves_prefix_across_turns() -> None:
    """Configured Memory flushes in blocks so subsequent turns share a stable prefix."""
    memory = Memory.from_defaults(
        session_id="prefix-cache-test",
        token_limit=100,
        chat_history_token_ratio=1.0,
        token_flush_size=40,
        tokenizer_fn=_word_tokenizer,
    )

    snapshots: List[List[ChatMessage]] = []
    for turn in range(12):
        for msg in _make_turn_messages(turn):
            memory.put(msg)
        snapshots.append(memory.get())

    # Compare consecutive snapshots after the buffer first reaches capacity.
    shared_after_full = [
        _shared_prefix_len(snapshots[i - 1], snapshots[i])
        for i in range(5, len(snapshots))
    ]
    assert shared_after_full
    # With block flushing, multiple consecutive turns after capacity retain a non-empty
    # shared prefix instead of shifting history[0] on every single turn.
    preserved_turns = sum(1 for shared in shared_after_full if shared > 0)
    assert preserved_turns >= len(shared_after_full) // 2
    assert max(shared_after_full) >= 4

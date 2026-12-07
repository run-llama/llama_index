import pytest

from llama_index.core.base.llms.types import ChatMessage, TextBlock


@pytest.mark.asyncio
async def test_text_merge_counts_inserted_separators() -> None:
    blocks = [TextBlock(text="ab"), TextBlock(text="cd"), TextBlock(text="ef")]

    merged = await TextBlock.amerge(blocks, chunk_size=4, tokenizer=list)

    assert [block.text for block in merged] == ["ab", "cd", "ef"]
    assert all(len(block.text) <= 4 for block in merged)


@pytest.mark.asyncio
async def test_text_merge_keeps_combined_text_that_fits() -> None:
    blocks = [TextBlock(text="ab"), TextBlock(text="cd"), TextBlock(text="ef")]

    merged = await TextBlock.amerge(blocks, chunk_size=5, tokenizer=list)

    assert [block.text for block in merged] == ["ab cd", "ef"]


@pytest.mark.asyncio
async def test_chat_message_merge_respects_joined_text_budget() -> None:
    messages = [
        ChatMessage(role="user", content="ab"),
        ChatMessage(role="user", content="cd"),
    ]

    merged = await ChatMessage.amerge(messages, chunk_size=4, tokenizer=list)

    assert len(merged) == 1
    assert [block.text for block in merged[0].blocks] == ["ab", "cd"]

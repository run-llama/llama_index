import pytest

from llama_index.core.base.llms.generic_utils import (
    astream_chat_response_to_completion_response,
    astream_completion_response_to_chat_response,
    async_stream_completion_response_to_chat_response,
    stream_chat_response_to_completion_response,
    stream_completion_response_to_chat_response,
)
from llama_index.core.base.llms.types import (
    ChatMessage,
    ChatResponse,
    CompletionResponse,
)

SYNC_ADAPTERS = [
    (stream_completion_response_to_chat_response, CompletionResponse(text="first")),
    (
        stream_chat_response_to_completion_response,
        ChatResponse(message=ChatMessage(content="first")),
    ),
]
ASYNC_ADAPTERS = [
    (astream_completion_response_to_chat_response, CompletionResponse(text="first")),
    (
        async_stream_completion_response_to_chat_response,
        CompletionResponse(text="first"),
    ),
    (
        astream_chat_response_to_completion_response,
        ChatResponse(message=ChatMessage(content="first")),
    ),
]


@pytest.mark.parametrize(("adapter", "response"), SYNC_ADAPTERS)
def test_closing_adapter_closes_source_generator(adapter, response):
    closed = []

    def source():
        try:
            yield response
            yield response
        finally:
            closed.append(True)

    stream = source()
    converted = adapter(stream)
    next(converted)
    converted.close()

    assert closed == [True]


@pytest.mark.parametrize(("adapter", "response"), SYNC_ADAPTERS)
def test_adapter_accepts_iterator_without_close(adapter, response):
    assert len(list(adapter(iter([response])))) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(("adapter", "response"), ASYNC_ADAPTERS)
async def test_closing_adapter_closes_async_source_generator(adapter, response):
    closed = []

    async def source():
        try:
            yield response
            yield response
        finally:
            closed.append(True)

    stream = source()
    converted = adapter(stream)
    await anext(converted)
    await converted.aclose()

    assert closed == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize(("adapter", "response"), ASYNC_ADAPTERS)
async def test_adapter_accepts_async_iterator_without_aclose(adapter, response):
    class AsyncIterator:
        def __init__(self):
            self.responses = iter([response])

        def __aiter__(self):
            return self

        async def __anext__(self):
            try:
                return next(self.responses)
            except StopIteration:
                raise StopAsyncIteration

    assert len([item async for item in adapter(AsyncIterator())]) == 1

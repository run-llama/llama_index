import asyncio

import pytest

from llama_index_instrumentation.dispatcher import Dispatcher, active_span_id
from llama_index_instrumentation.span_handlers.simple import SimpleSpanHandler


@pytest.fixture(autouse=True)
def restore_active_span():
    token = active_span_id.set(None)
    try:
        yield
    finally:
        active_span_id.reset(token)


@pytest.mark.asyncio
@pytest.mark.parametrize("as_task", [False, True])
async def test_failed_future_records_a_dropped_span_without_callback_errors(as_task):
    handler = SimpleSpanHandler()
    dispatcher = Dispatcher(span_handlers=[handler], propagate=False)
    loop = asyncio.get_running_loop()
    callback_errors = []
    previous_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda loop, context: callback_errors.append(context))
    error = ValueError("tool execution failed")

    async def fail():
        raise error

    @dispatcher.span
    def start():
        if as_task:
            return asyncio.create_task(fail())
        future = loop.create_future()
        future.set_exception(error)
        return future

    try:
        with pytest.raises(ValueError, match="tool execution failed") as raised:
            await start()
        await asyncio.sleep(0)

        assert raised.value is error
        assert not handler.open_spans
        assert not handler.completed_spans
        assert len(handler.dropped_spans) == 1
        assert handler.dropped_spans[0].metadata == {"error": "tool execution failed"}
        assert callback_errors == []
    finally:
        loop.set_exception_handler(previous_handler)


@pytest.mark.asyncio
async def test_successful_future_still_completes_its_span():
    handler = SimpleSpanHandler()
    dispatcher = Dispatcher(span_handlers=[handler], propagate=False)

    @dispatcher.span
    def start():
        future = asyncio.get_running_loop().create_future()
        future.set_result(42)
        return future

    assert await start() == 42
    await asyncio.sleep(0)

    assert not handler.open_spans
    assert len(handler.completed_spans) == 1
    assert not handler.dropped_spans

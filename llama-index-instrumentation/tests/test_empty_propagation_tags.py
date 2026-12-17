import pytest

from llama_index_instrumentation.dispatcher import (
    Dispatcher,
    _INSTRUMENT_TAGS_KEY,
    active_instrument_tags,
)
from llama_index_instrumentation.span_handlers.simple import SimpleSpanHandler


@pytest.mark.parametrize("context", [{}, {_INSTRUMENT_TAGS_KEY: {}}])
def test_restore_empty_tags_clears_previous_request(context):
    handler = SimpleSpanHandler()
    dispatcher = Dispatcher(span_handlers=[handler], propagate=False)
    token = active_instrument_tags.set({"request_id": "previous"})

    @dispatcher.span
    def next_request():
        return 42

    try:
        dispatcher.restore_propagation_context(context)
        assert next_request() == 42

        assert active_instrument_tags.get() == {}
        assert handler.completed_spans[0].tags == {}
    finally:
        active_instrument_tags.reset(token)


def test_empty_capture_roundtrip_replaces_existing_tags():
    dispatcher = Dispatcher(propagate=False)
    token = active_instrument_tags.set({})
    try:
        captured = dispatcher.capture_propagation_context()
        active_instrument_tags.set({"request_id": "previous"})

        dispatcher.restore_propagation_context(captured)

        assert active_instrument_tags.get() == {}
    finally:
        active_instrument_tags.reset(token)


def test_restore_nonempty_tags_still_copies_the_payload():
    dispatcher = Dispatcher(propagate=False)
    tags = {"request_id": "current"}
    token = active_instrument_tags.set({"request_id": "previous"})
    try:
        dispatcher.restore_propagation_context({_INSTRUMENT_TAGS_KEY: tags})
        tags["request_id"] = "changed"

        assert active_instrument_tags.get() == {"request_id": "current"}
    finally:
        active_instrument_tags.reset(token)

"""The streaming handler's response timeout is a duration, so it must not read the wall clock."""

import time as real_time
from unittest.mock import patch

from llama_index.core.langchain_helpers.streaming import (
    StreamingGeneratorCallbackHandler,
)


class ForwardJumpClock:
    """Wall clock jumping hours forward after the first read; monotonic advancing a millisecond per read."""

    def __init__(self) -> None:
        self._wall = 1_000.0
        self._monotonic = 0.0
        self._reads = 0

    def time(self) -> float:
        self._reads += 1
        if self._reads > 1:
            self._wall += 10_000.0
        return self._wall

    def monotonic(self) -> float:
        self._monotonic += 0.001
        return self._monotonic

    def sleep(self, seconds: float) -> None:
        pass

    def __getattr__(self, name: str):
        return getattr(real_time, name)


def test_a_forward_clock_jump_does_not_time_out_the_response() -> None:
    """
    `timeout` is elapsed time, so a clock correction must not end the stream.

    A wall clock that steps forward between the start of the wait and the first
    deadline check makes the very first pass believe the timeout has passed, and
    `get_response_gen` raises `TimeoutError` although no time went by.
    """
    handler = StreamingGeneratorCallbackHandler()
    handler.on_llm_new_token("hello")
    handler.on_llm_end(None)

    with patch("llama_index.core.langchain_helpers.streaming.time", ForwardJumpClock()):
        assert list(handler.get_response_gen(timeout=120.0)) == ["hello"]

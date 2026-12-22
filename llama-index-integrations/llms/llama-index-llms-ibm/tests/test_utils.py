from typing import Any, Dict, List, Optional

from llama_index.llms.ibm.utils import update_tool_calls


def _tool_call_delta(
    index: int,
    call_id: Optional[str] = None,
    name: Optional[str] = None,
    arguments: Optional[str] = None,
) -> Dict[str, Any]:
    delta: Dict[str, Any] = {"index": index, "type": "function"}
    if call_id is not None:
        delta["id"] = call_id
    if name is not None or arguments is not None:
        function: Dict[str, Any] = {}
        if name is not None:
            function["name"] = name
        if arguments is not None:
            function["arguments"] = arguments
        delta["function"] = function
    return delta


def test_update_tool_calls_merges_interleaved_stream() -> None:
    tool_calls: List[Dict[str, Any]] = []
    for delta in [
        _tool_call_delta(0, call_id="call_weather", name="get_weather", arguments=""),
        _tool_call_delta(1, call_id="call_time", name="get_time", arguments=""),
        _tool_call_delta(0, arguments='{"city": "Paris"}'),
        _tool_call_delta(1, arguments='{"timezone": "CET"}'),
    ]:
        tool_calls = update_tool_calls(tool_calls, [delta])

    assert tool_calls == [
        {
            "index": 0,
            "id": "call_weather",
            "type": "function",
            "function": {
                "name": "get_weather",
                "arguments": '{"city": "Paris"}',
            },
        },
        {
            "index": 1,
            "id": "call_time",
            "type": "function",
            "function": {
                "name": "get_time",
                "arguments": '{"timezone": "CET"}',
            },
        },
    ]


def test_update_tool_calls_merges_all_deltas_in_chunk() -> None:
    tool_calls = update_tool_calls(
        [],
        [
            _tool_call_delta(
                0, call_id="call_weather", name="get_weather", arguments=""
            ),
            _tool_call_delta(1, call_id="call_time", name="get_time", arguments=""),
        ],
    )
    assert len(tool_calls) == 2

    # The next chunk carries continuations for both calls at once, in reverse order.
    tool_calls = update_tool_calls(
        tool_calls,
        [
            _tool_call_delta(1, arguments='{"timezone": "CET"}'),
            _tool_call_delta(0, arguments='{"city": "Paris"}'),
        ],
    )

    assert tool_calls == [
        {
            "index": 0,
            "id": "call_weather",
            "type": "function",
            "function": {
                "name": "get_weather",
                "arguments": '{"city": "Paris"}',
            },
        },
        {
            "index": 1,
            "id": "call_time",
            "type": "function",
            "function": {
                "name": "get_time",
                "arguments": '{"timezone": "CET"}',
            },
        },
    ]

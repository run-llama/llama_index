import pytest

from llama_index.core.graph_stores import utils
from llama_index.core.graph_stores.utils import LIST_LIMIT, value_sanitize


def test_value_sanitize_drops_oversized_lists() -> None:
    oversized = list(range(LIST_LIMIT))
    assert value_sanitize({"keep": [1, 2], "drop": oversized}) == {"keep": [1, 2]}
    assert value_sanitize([1, oversized, 2]) == [1, 2]
    assert value_sanitize(oversized) is None


def test_value_sanitize_nested_lists() -> None:
    assert value_sanitize({"a": [[1, [2]], {"b": [3]}]}) == {
        "a": [[1, [2]], {"b": [3]}]
    }


def test_value_sanitize_sanitizes_each_nested_list_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Regression test: sanitizing each list item twice (once to filter,
    # once for the value) made nested lists cost exponential time in
    # their depth. Depth 20 took ~0.7s and depth 25 ~16s before the fix.
    calls = 0
    original = utils.value_sanitize

    def counting_value_sanitize(value):  # type: ignore[no-untyped-def]
        nonlocal calls
        calls += 1
        return original(value)

    monkeypatch.setattr(utils, "value_sanitize", counting_value_sanitize)

    depth = 20
    value = 1
    for _ in range(depth):
        value = [value]

    result = counting_value_sanitize(value)

    # One call per nesting level, plus one for the innermost value.
    assert calls == depth + 1
    for _ in range(depth):
        assert isinstance(result, list) and len(result) == 1
        result = result[0]
    assert result == 1

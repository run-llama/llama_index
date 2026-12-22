from llama_index.core.output_parsers.utils import (
    extract_json_str,
    parse_json_markdown,
)


def test_extract_json_str() -> None:
    input = """\
Here is the valid JSON:
{
    "title": "TestModel",
    "attr_dict": {
        "test_attr": "test_attr",
        "foo": 2
    }
}\
"""
    expected = """\
{
    "title": "TestModel",
    "attr_dict": {
        "test_attr": "test_attr",
        "foo": 2
    }
}\
"""
    assert extract_json_str(input) == expected


def test_parse_json_markdown_trailing_prose_and_uppercase_fence() -> None:
    text = '```json\n{"a": 1}\n```\nNote: see {other} details.'
    assert parse_json_markdown(text) == {"a": 1}

    upper = '```JSON\n{"b": 2}\n```\nTrailing {braces}.'
    assert parse_json_markdown(upper) == {"b": 2}

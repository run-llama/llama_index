from llama_index.core.output_parsers.utils import (
    _marshal_llm_to_json,
    extract_json_str,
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


def test_marshal_llm_to_json_without_opening_bracket() -> None:
    assert _marshal_llm_to_json("foo]") == ""
    assert _marshal_llm_to_json("foo}") == ""
    assert _marshal_llm_to_json("no brackets at all") == ""

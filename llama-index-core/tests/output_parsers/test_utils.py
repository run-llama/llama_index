import pytest

from llama_index.core.output_parsers.utils import extract_json_str, parse_code_markdown


@pytest.mark.parametrize(
    ("text", "only_last", "expected"),
    [
        ("```first()```", True, ["first()"]),
        ("```first()```\n```last()```", True, ["last()"]),
        ("```first()```\n```last()```", False, ["first()", "last()"]),
        ("plain_code()", True, ["plain_code()"]),
    ],
)
def test_parse_code_markdown_returns_list(
    text: str, only_last: bool, expected: list[str]
) -> None:
    assert parse_code_markdown(text, only_last=only_last) == expected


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

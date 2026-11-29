import json

from llama_index.core.prompts import PromptTemplate
from llama_index.core.prompts.utils import format_string, get_template_vars


def test_get_template_vars() -> None:
    template = "hello {text} {foo}"
    template_vars = get_template_vars(template)
    assert template_vars == ["text", "foo"]


def test_safe_formatter_collapses_escaped_braces() -> None:
    assert format_string("{{literal}}") == "{literal}"
    assert (
        format_string(
            "{{",
        )
        == "{"
    )
    assert format_string("}}") == "}}"  # unmatched closer is left untouched


def test_safe_formatter_escaped_braces_are_not_substituted() -> None:
    # str.format renders "{{x}}" as the literal "{x}", even if x is a variable
    assert format_string("{{x}}", x="V") == "{x}"
    assert format_string("{{{x}}}", x="V") == "{V}"


def test_safe_formatter_known_and_unknown_keys() -> None:
    assert format_string("{a} and {b}", a="1") == "1 and {b}"
    assert format_string("{{a}} {a} {missing}", a="1") == "{a} 1 {missing}"


def test_safe_formatter_escaped_json_example() -> None:
    template = 'Respond with {{"query": "{query_str}", "filters": [{{"key": "a", "value": 1}}]}}'
    result = format_string(template, query_str="cats")
    assert (
        result
        == 'Respond with {"query": "cats", "filters": [{"key": "a", "value": 1}]}'
    )
    assert json.loads(result.removeprefix("Respond with ")) == {
        "query": "cats",
        "filters": [{"key": "a", "value": 1}],
    }


def test_safe_formatter_unescaped_json_is_unchanged() -> None:
    template = '{"a": {"b": {"c": 1}}} {x}'
    assert format_string(template, x="y") == '{"a": {"b": {"c": 1}}} y'


def test_safe_formatter_does_not_rescan_substituted_values() -> None:
    assert format_string("{a}", a="{{b}}") == "{{b}}"


def test_prompt_template_collapses_escaped_braces() -> None:
    prompt = PromptTemplate('Example: {{"q": "{query_str}"}}')
    assert prompt.format(query_str="hi") == 'Example: {"q": "hi"}'
    assert prompt.template_vars == ["query_str"]
    partial = prompt.partial_format(query_str="hi")
    assert partial.format() == 'Example: {"q": "hi"}'


def test_get_template_vars_ignores_escaped_braces() -> None:
    assert get_template_vars("{{not_a_var}} {a} {{{b}}}") == ["a", "b"]

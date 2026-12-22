import pytest

from llama_index.core.prompts.rich import RichPromptTemplate


@pytest.mark.parametrize(
    ("template", "expected"),
    [
        ("Explain endchat for {{ name }}.", "Explain endchat for Jane."),
        ("{# endchat #}Hello {{ name }}", "Hello Jane"),
        ("{{ 'endchat' }} {{ name }}", "endchat Jane"),
        (
            "{% raw %}{% endchat %}{% endraw %} {{ name }}",
            "{% endchat %} Jane",
        ),
        (
            "{% raw %}{% chat role='user' %}ignored{% endchat %}{% endraw %}",
            "{% chat role='user' %}ignored{% endchat %}",
        ),
        ("{# {% chat %}{% endchat %} #}Hello {{ name }}", "Hello Jane"),
    ],
)
def test_literal_chat_markers_keep_text_prompt_format(template, expected):
    prompt = RichPromptTemplate(template)

    assert prompt.format(name="Jane") == expected
    assert not prompt.is_chat_template


@pytest.mark.parametrize(
    "template",
    [
        "{% chat role='user' %}Hello {{ name }}{% endchat %}",
        "{%- chat role='user' -%}Hello {{ name }}{%- endchat -%}",
    ],
)
def test_actual_chat_tags_still_use_chat_format(template):
    prompt = RichPromptTemplate(template)

    assert prompt.is_chat_template
    assert prompt.format(name="Jane") == "user: Hello Jane\nassistant: "

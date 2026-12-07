import pytest

from llama_index.core.llms.mock import MockLLM
from llama_index.core.prompts import PromptTemplate, SelectorPromptTemplate


@pytest.mark.parametrize("outer_conditional", [False, True])
@pytest.mark.parametrize("as_messages", [False, True])
def test_nested_selector_receives_the_llm(outer_conditional, as_messages) -> None:
    llm = MockLLM()
    inner = SelectorPromptTemplate(
        default_template=PromptTemplate("default: {question}"),
        conditionals=[
            (lambda candidate: candidate is llm, PromptTemplate("selected: {question}"))
        ],
    )
    outer = (
        SelectorPromptTemplate(
            default_template=PromptTemplate("outer default: {question}"),
            conditionals=[(lambda candidate: candidate is llm, inner)],
        )
        if outer_conditional
        else SelectorPromptTemplate(default_template=inner)
    )

    if as_messages:
        result = outer.format_messages(llm=llm, question="why?")[0].content
    else:
        result = outer.format(llm=llm, question="why?")

    assert result == "selected: why?"


def test_nested_selector_without_llm_uses_default() -> None:
    inner = SelectorPromptTemplate(
        default_template=PromptTemplate("default: {question}"),
        conditionals=[(lambda llm: True, PromptTemplate("selected: {question}"))],
    )
    outer = SelectorPromptTemplate(default_template=inner)

    assert outer.format(question="why?") == "default: why?"
    assert outer.format_messages(question="why?")[0].content == "default: why?"

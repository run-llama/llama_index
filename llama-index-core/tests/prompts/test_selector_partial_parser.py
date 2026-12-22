import pytest

from llama_index.core.llms.mock import MockLLM
from llama_index.core.prompts import PromptTemplate, SelectorPromptTemplate
from llama_index.core.types import BaseOutputParser


class InstructionsParser(BaseOutputParser):
    def __init__(self, instruction: str):
        self.instruction = instruction

    def parse(self, output: str) -> str:
        return output

    def format(self, query: str) -> str:
        return query + "\n" + self.instruction


@pytest.mark.parametrize("select_conditional", [False, True])
@pytest.mark.parametrize("as_messages", [False, True])
def test_partial_selector_preserves_updated_output_parser(
    select_conditional, as_messages
):
    original_parser = InstructionsParser("Old format.")
    updated_parser = InstructionsParser("Use JSON.")
    prompt = SelectorPromptTemplate(
        default_template=PromptTemplate(
            "Answer {question}", output_parser=original_parser
        ),
        conditionals=[
            (lambda llm: select_conditional, PromptTemplate("Answer {question}"))
        ],
    )
    prompt.output_parser = updated_parser

    partial = prompt.partial_format(question="why?")
    llm = MockLLM()
    result = (
        partial.format_messages(llm=llm)[0].content
        if as_messages
        else partial.format(llm=llm)
    )

    assert result == "Answer why?\nUse JSON."
    assert partial.output_parser is updated_parser
    assert prompt.output_parser is updated_parser
    assert prompt.default_template.output_parser is original_parser


def test_partial_selector_without_parser_keeps_plain_text():
    prompt = SelectorPromptTemplate(
        default_template=PromptTemplate("Answer {question}")
    )

    assert prompt.partial_format(question="why?").format() == "Answer why?"

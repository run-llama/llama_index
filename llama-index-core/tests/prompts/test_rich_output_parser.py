from llama_index.core.prompts.rich import RichPromptTemplate
from llama_index.core.types import BaseOutputParser


class JsonInstructionsParser(BaseOutputParser):
    def parse(self, output: str) -> str:
        return output

    def format(self, query: str) -> str:
        return query + "\nRespond with JSON."


def test_text_template_includes_output_parser_instructions() -> None:
    prompt = RichPromptTemplate(
        "Answer {{ question }}", output_parser=JsonInstructionsParser()
    )

    assert prompt.format(question="why?") == "Answer why?\nRespond with JSON."


def test_partial_text_template_keeps_output_parser_instructions() -> None:
    prompt = RichPromptTemplate(
        "Answer {{ question }}", output_parser=JsonInstructionsParser()
    ).partial_format(question="why?")

    assert prompt.format() == "Answer why?\nRespond with JSON."


def test_chat_template_applies_output_parser_once() -> None:
    prompt = RichPromptTemplate(
        "{% chat role='user' %}Answer {{ question }}{% endchat %}",
        output_parser=JsonInstructionsParser(),
    )

    assert prompt.format(question="why?").count("Respond with JSON.") == 1


def test_text_template_without_output_parser() -> None:
    assert (
        RichPromptTemplate("Answer {{ question }}").format(question="why?")
        == "Answer why?"
    )

import pytest

from llama_index.core.prompts import PromptTemplate
from llama_index.core.types import BaseOutputParser


class InstructionsParser(BaseOutputParser):
    def parse(self, output: str) -> str:
        return output

    def format(self, query: str) -> str:
        return query + "\nUse JSON."

    def __deepcopy__(self, memo):
        raise TypeError("parser cannot be copied")


def test_failed_partial_copy_preserves_original_parser() -> None:
    class UncopyableMetadata:
        def __deepcopy__(self, memo):
            raise TypeError("metadata cannot be copied")

    parser = InstructionsParser()
    prompt = PromptTemplate(
        "Answer {question}",
        output_parser=parser,
        metadata={"resource": UncopyableMetadata()},
    )

    with pytest.raises(TypeError, match="metadata cannot be copied"):
        prompt.partial_format(question="why?")

    assert prompt.output_parser is parser
    assert prompt.format(question="why?") == "Answer why?\nUse JSON."


def test_original_parser_remains_visible_during_partial_copy() -> None:
    observed = []

    class ObserveCopy:
        def __deepcopy__(self, memo):
            observed.append(prompt.format(question="why?"))
            return self

    prompt = PromptTemplate(
        "Answer {question}",
        output_parser=InstructionsParser(),
        metadata={"observer": ObserveCopy()},
    )

    prompt.partial_format(question="why?")

    assert observed == ["Answer why?\nUse JSON."]


def test_partial_copy_reuses_uncopyable_parser_and_copies_mutable_state() -> None:
    parser = InstructionsParser()
    prompt = PromptTemplate(
        "Answer {question}", output_parser=parser, metadata={"labels": ["original"]}
    )

    partial = prompt.partial_format(question="why?")
    partial.metadata["labels"].append("partial")

    assert partial.output_parser is parser
    assert prompt.output_parser is parser
    assert prompt.kwargs == {}
    assert prompt.metadata["labels"] == ["original"]
    assert partial.format() == "Answer why?\nUse JSON."

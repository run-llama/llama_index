import asyncio
import json
from unittest.mock import Mock

import pytest
from llama_index.core.question_gen.types import (
    BaseQuestionGenerator,
    SubQuestion,
    SubQuestionList,
)
from llama_index.core.schema import QueryBundle
from llama_index.core.tools.types import ToolMetadata
from llama_index.program.guidance import GuidancePydanticProgram
from llama_index.question_gen.guidance import GuidanceQuestionGenerator


def test_class():
    names_of_base_classes = [b.__name__ for b in GuidanceQuestionGenerator.__mro__]
    assert BaseQuestionGenerator.__name__ in names_of_base_classes


@pytest.mark.parametrize("use_async", [False, True])
def test_generate_sub_questions(use_async: bool) -> None:
    tools = [
        ToolMetadata(name="sales", description="Sales by year"),
        ToolMetadata(name="costs", description="Costs by year"),
    ]
    query = QueryBundle(query_str="How profitable was 2024?")
    questions = [
        SubQuestion(sub_question="What were sales in 2024?", tool_name="sales"),
        SubQuestion(sub_question="What were costs in 2024?", tool_name="costs"),
    ]
    program = Mock(
        spec=GuidancePydanticProgram, return_value=SubQuestionList(items=questions)
    )
    generator = GuidanceQuestionGenerator(program)

    if use_async:
        result = asyncio.run(generator.agenerate(tools, query))
    else:
        result = generator.generate(tools, query)

    program.assert_called_once()
    assert program.call_args.kwargs["query_str"] == query.query_str
    assert json.loads(program.call_args.kwargs["tools_str"]) == {
        "sales": "Sales by year",
        "costs": "Costs by year",
    }
    assert result == questions

from unittest.mock import Mock

import pytest

from llama_index.core.tools.function_tool import FunctionTool
from llama_index.core.tools.query_plan import QueryPlanTool


@pytest.mark.parametrize("duplicate_id", [0, 7, -1])
def test_query_plan_rejects_duplicate_ids_before_execution(duplicate_id: int) -> None:
    executed = []

    def lookup(query: str) -> str:
        executed.append(query)
        return query

    synthesizer = Mock()
    tool = QueryPlanTool.from_defaults(
        [FunctionTool.from_defaults(lookup)], response_synthesizer=synthesizer
    )

    with pytest.raises(ValueError, match="Duplicate query node ID"):
        tool(
            nodes=[
                {
                    "id": duplicate_id,
                    "query_str": "first question",
                    "tool_name": "lookup",
                },
                {
                    "id": duplicate_id,
                    "query_str": "second question",
                    "tool_name": "lookup",
                },
            ]
        )

    assert executed == []
    synthesizer.synthesize.assert_not_called()


def test_query_plan_unique_id_still_executes() -> None:
    def lookup(query: str) -> str:
        return f"result: {query}"

    tool = QueryPlanTool.from_defaults(
        [FunctionTool.from_defaults(lookup)], response_synthesizer=Mock()
    )

    result = tool(nodes=[{"id": 7, "query_str": "question", "tool_name": "lookup"}])

    assert result.content == "result: question"

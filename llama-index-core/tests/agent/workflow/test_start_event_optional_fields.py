import json

import pytest

from llama_index.core.agent.workflow.workflow_events import AgentWorkflowStartEvent


@pytest.mark.parametrize("omitted", ["user_msg", "chat_history", "max_iterations"])
def test_start_event_serializes_omitted_optional_fields(omitted):
    data = {
        "user_msg": "Answer the question",
        "chat_history": [{"role": "user", "content": "Question"}],
        "max_iterations": 5,
    }
    data.pop(omitted)
    event = AgentWorkflowStartEvent(**data, memory=object())

    dumped = json.loads(event.model_dump_json())
    restored = AgentWorkflowStartEvent.model_validate(dumped)

    assert dumped[omitted] is None
    assert restored.get(omitted) is None
    assert set(dumped) == {
        "user_msg",
        "chat_history",
        "max_iterations",
        "early_stopping_method",
    }
    assert "memory" not in dumped


def test_start_event_serialization_keeps_explicit_options():
    event = AgentWorkflowStartEvent(
        user_msg="Question",
        chat_history=[],
        max_iterations=3,
        early_stopping_method="generate",
        memory=object(),
    )

    assert json.loads(event.model_dump_json()) == {
        "user_msg": "Question",
        "chat_history": [],
        "max_iterations": 3,
        "early_stopping_method": "generate",
    }

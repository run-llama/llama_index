import json
from datetime import date, datetime, timezone
from decimal import Decimal
from uuid import UUID

import pytest

from llama_index.core.agent.workflow.workflow_events import AgentStreamStructuredOutput
from llama_index.core.bridge.pydantic import BaseModel


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (date(2026, 12, 7), "2026-12-07"),
        (datetime(2026, 12, 7, 9, 30, tzinfo=timezone.utc), "2026-12-07T09:30:00Z"),
        (Decimal("1.25"), "1.25"),
        (
            UUID("12345678-1234-5678-1234-567812345678"),
            "12345678-1234-5678-1234-567812345678",
        ),
        (42, 42),
    ],
)
def test_structured_stream_string_supports_pydantic_json_values(value, expected):
    event = AgentStreamStructuredOutput(output={"value": value})

    assert json.loads(str(event)) == {"value": expected}
    assert event.output["value"] == value


def test_structured_stream_string_serializes_nested_models():
    class Delivery(BaseModel):
        due: date

    event = AgentStreamStructuredOutput(
        output={"delivery": Delivery(due=date(2026, 12, 7))}
    )

    assert json.loads(str(event)) == {"delivery": {"due": "2026-12-07"}}

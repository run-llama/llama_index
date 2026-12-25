import pytest
from mcp import Client

from llama_index.core.workflow import StartEvent, StopEvent, Workflow, step
from llama_index.tools.mcp import workflow_as_mcp


class Visit(StartEvent):
    name: str


class GuestBook(Workflow):
    def __init__(self, prefix: str) -> None:
        super().__init__()
        self.prefix = prefix
        self.names: list[str] = []

    @step
    async def record(self, ev: Visit) -> StopEvent:
        self.names.append(ev.name)
        return StopEvent(result=self.prefix + ", ".join(self.names))


@pytest.mark.asyncio
async def test_factory_isolates_calls_within_and_across_clients() -> None:
    created = 0

    def make_workflow() -> GuestBook:
        nonlocal created
        created += 1
        return GuestBook("Guests: ")

    app = workflow_as_mcp(make_workflow, workflow_name="visit", start_event_model=Visit)
    assert created == 0

    async with Client(app) as client:
        for name in ("Alice", "Bob"):
            result = await client.call_tool("visit", {"run_args": {"name": name}})
            assert result.content[0].text == f"Guests: {name}"

    async with Client(app) as client:
        result = await client.call_tool("visit", {"run_args": {"name": "Eve"}})
        assert result.content[0].text == "Guests: Eve"
    assert created == 3


def test_factory_requires_registration_metadata() -> None:
    with pytest.raises(ValueError, match="workflow_name"):
        workflow_as_mcp(lambda: GuestBook(""), start_event_model=Visit)
    with pytest.raises(ValueError, match="start_event_model"):
        workflow_as_mcp(lambda: GuestBook(""), workflow_name="visit")


@pytest.mark.asyncio
async def test_configured_instance_is_reused() -> None:
    workflow = GuestBook("Visitors: ")
    app = workflow_as_mcp(workflow)
    async with Client(app) as client:
        await client.call_tool("GuestBook", {"run_args": {"name": "Alice"}})
        result = await client.call_tool("GuestBook", {"run_args": {"name": "Bob"}})
    assert result.content[0].text == "Visitors: Alice, Bob"
    assert workflow.names == ["Alice", "Bob"]

import pytest

from llama_index.core.agent.workflow import AgentWorkflow, FunctionAgent
from llama_index.core.agent.workflow.multi_agent_workflow import handoff
from llama_index.core.llms.mock import MockFunctionCallingLLM
from llama_index.core.workflow import Context


async def make_context(can_handoff_to):
    agents = [
        FunctionAgent(name=name, description=name, llm=MockFunctionCallingLLM())
        for name in ["research", "writer"]
    ]
    ctx = Context(AgentWorkflow(agents=agents, root_agent="research"))
    await ctx.store.set("agents", ["research", "writer"])
    await ctx.store.set("current_agent_name", "research")
    await ctx.store.set("can_handoff_to", {"research": can_handoff_to})
    return ctx


@pytest.mark.asyncio
@pytest.mark.parametrize("can_handoff_to", [None, ["research", "writer"]])
async def test_handoff_does_not_schedule_the_current_agent(can_handoff_to):
    ctx = await make_context(can_handoff_to)

    result = await handoff(ctx, to_agent="research", reason="Continue researching")

    assert "cannot hand off to itself" in result
    assert await ctx.store.get("next_agent", default=None) is None


@pytest.mark.asyncio
async def test_handoff_to_another_allowed_agent_still_succeeds():
    ctx = await make_context(["writer"])

    await handoff(ctx, to_agent="writer", reason="Write the answer")

    assert await ctx.store.get("next_agent") == "writer"

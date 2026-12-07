import pytest

from llama_index.core.agent.workflow import AgentWorkflow, FunctionAgent, ReActAgent
from llama_index.core.llms.mock import MockFunctionCallingLLM


@pytest.mark.parametrize("agent_type", [FunctionAgent, ReActAgent])
def test_workflow_rejects_duplicate_agent_names(agent_type):
    agents = [
        agent_type(
            name="research",
            description=description,
            llm=MockFunctionCallingLLM(),
        )
        for description in ["Search source documents", "Analyze documents"]
    ]

    with pytest.raises(ValueError, match="Agent names must be unique"):
        AgentWorkflow(agents=agents, root_agent="research")


def test_workflow_rejects_the_same_agent_registered_twice():
    agent = FunctionAgent(
        name="research", description="Search documents", llm=MockFunctionCallingLLM()
    )

    with pytest.raises(ValueError, match="Agent names must be unique"):
        AgentWorkflow(agents=[agent, agent], root_agent="research")


def test_distinct_agents_are_preserved():
    research = FunctionAgent(
        name="research", description="Search documents", llm=MockFunctionCallingLLM()
    )
    writer = FunctionAgent(
        name="writer", description="Write the answer", llm=MockFunctionCallingLLM()
    )

    workflow = AgentWorkflow(agents=[research, writer], root_agent="research")

    assert workflow.agents == {"research": research, "writer": writer}
    assert workflow.root_agent == "research"

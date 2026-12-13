import json
from importlib.metadata import version

import httpx
import pytest
from ollama import AsyncClient, Client
from packaging.version import Version

from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.llms import ChatMessage
from llama_index.core.tools import FunctionTool
from llama_index.llms.ollama import Ollama
from llama_index.llms.ollama.base import get_additional_kwargs


def test_get_additional_kwargs():
    response = {"key1": "value1", "key2": "value2", "exclude_me": "value3"}
    exclude = ("exclude_me", "exclude_me_too")

    expected = {"key1": "value1", "key2": "value2"}

    actual = get_additional_kwargs(response, exclude)

    assert actual == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("named_results", [False, True])
async def test_tool_result_names_reach_ollama(
    async_mode: bool, named_results: bool
) -> None:
    messages = [
        ChatMessage(role="user", content="Compare the working tree and index."),
        ChatMessage(
            role="assistant",
            additional_kwargs={
                "tool_calls": [
                    {"function": {"name": name, "arguments": {}}}
                    for name in ("git_diff", "git_diff_cached")
                ]
            },
        ),
    ]
    for name in ("git_diff", "git_diff_cached"):
        messages.append(
            ChatMessage(
                role="tool",
                content="No changes.",
                additional_kwargs={"tool_name": name} if named_results else {},
            )
        )

    def handle_request(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        expected_results = [
            {"role": "tool", "content": "No changes.", "tool_name": name}
            if named_results
            else {"role": "tool", "content": "No changes."}
            for name in ("git_diff", "git_diff_cached")
        ]
        assert payload["messages"][-2:] == expected_results
        return httpx.Response(
            200,
            json={
                "model": "local-model",
                "message": {"role": "assistant", "content": "Both are clean."},
                "done": True,
            },
        )

    transport = httpx.MockTransport(handle_request)
    if async_mode:
        async_client = AsyncClient(transport=transport)
        llm = Ollama(
            model="local-model", context_window=4096, async_client=async_client
        )
        response = await llm.achat(messages)
    else:
        client = Client(transport=transport)
        llm = Ollama(model="local-model", context_window=4096, client=client)
        response = llm.chat(messages)

    assert response.message.content == "Both are clean."


@pytest.mark.asyncio
@pytest.mark.skipif(
    Version(version("llama-index-core")) < Version("0.14.28"),
    reason="Built-in agent tool-name metadata requires llama-index-core>=0.14.28",
)
async def test_function_agent_tool_result_names_reach_ollama() -> None:
    def first_tool() -> str:
        """Get the first result."""
        return "First result"

    def second_tool() -> str:
        """Get the second result."""
        return "Second result"

    requests = []

    def handle_request(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        requests.append(payload)
        if len(requests) == 1:
            message = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": name, "arguments": {}}}
                    for name in ("first_tool", "second_tool")
                ],
            }
        else:
            results = [
                message for message in payload["messages"] if message["role"] == "tool"
            ]
            assert results == [
                {"role": "tool", "content": "First result", "tool_name": "first_tool"},
                {
                    "role": "tool",
                    "content": "Second result",
                    "tool_name": "second_tool",
                },
            ]
            message = {"role": "assistant", "content": "Both results received."}
        return httpx.Response(
            200, json={"model": "local-model", "message": message, "done": True}
        )

    async with AsyncClient(transport=httpx.MockTransport(handle_request)) as client:
        agent = FunctionAgent(
            llm=Ollama(model="local-model", context_window=4096, async_client=client),
            tools=[
                FunctionTool.from_defaults(fn=first_tool),
                FunctionTool.from_defaults(fn=second_tool),
            ],
            streaming=False,
        )
        result = await agent.run(user_msg="Get both results.")

    assert result.response.content == "Both results received."
    assert len(requests) == 2

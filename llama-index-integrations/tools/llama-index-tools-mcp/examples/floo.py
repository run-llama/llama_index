"""Connect a LlamaIndex agent to the Floo MCP server.

floo (https://getfloo.com) lets you build and run production web apps
with your agent: hosting, Postgres, auth, scheduled jobs and storage,
managed through MCP. Its MCP server is remote and available at
https://api.getfloo.com/mcp over Streamable HTTP.

Usage:
    export FLOO_KEY="your-floo-api-key"
    export OPENAI_API_KEY="your-openai-api-key"
    python floo.py
"""

import asyncio
import os

from llama_index.core.agent.workflow import FunctionAgent
from llama_index.llms.openai import OpenAI
from llama_index.tools.mcp import BasicMCPClient, McpToolSpec

FLOO_MCP_URL = "https://api.getfloo.com/mcp"


async def main() -> None:
    # The Floo MCP server authenticates with a Bearer header carrying
    # your floo API key (OAuth is also supported).
    mcp_client = BasicMCPClient(
        FLOO_MCP_URL,
        headers={"Authorization": f"Bearer {os.environ['FLOO_KEY']}"},
    )
    mcp_tool_spec = McpToolSpec(client=mcp_client)

    # Load the Floo tools (list_apps, create_app, plan_deploy,
    # list_deploys, get_logs, set_env_var, and more).
    tools = await mcp_tool_spec.to_tool_list_async()
    print(f"Loaded {len(tools)} tools from floo:")
    for tool in tools:
        print(f"  - {tool.metadata.name}")

    agent = FunctionAgent(
        tools=tools,
        llm=OpenAI(model="gpt-4o-mini"),
        system_prompt="You are a helpful assistant that can build and run web apps on floo.",
    )

    response = await agent.run("List my floo apps.")
    print(response)


if __name__ == "__main__":
    asyncio.run(main())

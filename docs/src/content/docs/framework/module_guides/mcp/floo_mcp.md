---
title: Floo MCP Server & Tools
---

[Floo](https://getfloo.com) lets you build and run production web apps with your agent: hosting, Postgres, auth, scheduled jobs and storage, managed through MCP. Its MCP server is remote, so a LlamaIndex agent can list, create and deploy apps, read logs and set environment variables without running anything locally.

## Installation

```bash
pip install llama-index-tools-mcp
```

## Setup

The Floo MCP server is available at `https://api.getfloo.com/mcp` over Streamable HTTP. It accepts an `Authorization: Bearer` header with your Floo API key (the server also supports OAuth). Set your key in the environment:

```bash
export FLOO_KEY="your-floo-api-key"
```

See the [Floo MCP guide](https://getfloo.com/docs/guides/mcp) for how to get a key.

## Usage

Connect with `BasicMCPClient`, passing the Bearer header, and load the Floo tools with `McpToolSpec`:

```python
import os

from llama_index.tools.mcp import BasicMCPClient, McpToolSpec

# Connect to the Floo MCP server (Streamable HTTP is the default
# transport for URLs that do not end in /sse)
mcp_client = BasicMCPClient(
    "https://api.getfloo.com/mcp",
    headers={"Authorization": f"Bearer {os.environ['FLOO_KEY']}"},
)
mcp_tool_spec = McpToolSpec(client=mcp_client)

# Get tools (including list_apps, create_app, plan_deploy,
# list_deploys, get_logs and set_env_var)
tools = await mcp_tool_spec.to_tool_list_async()
```

You can also limit the tools that are loaded by passing a list of tool names:

```python
mcp_tool_spec = McpToolSpec(
    client=mcp_client,
    allowed_tools=["list_apps", "create_app", "plan_deploy", "get_logs"],
)
```

## Using with Agents

Once you have the list of tools, plug it into any existing agent:

```python
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.llms.openai import OpenAI

agent = FunctionAgent(
    tools=tools,
    llm=OpenAI(model="gpt-5-mini"),
    system_prompt="You are a helpful assistant that can build and run web apps on Floo.",
)

response = await agent.run("List my Floo apps and show the latest deploy logs for the first one")
```

A runnable version of this example lives in the `llama-index-tools-mcp` package at `examples/floo.py`.

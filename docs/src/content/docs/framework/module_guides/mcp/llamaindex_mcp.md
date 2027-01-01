---
title: Using MCP Tools with LlamaIndex
---

LlamaIndex provides robust support for consuming MCP servers through the `llama-index-tools-mcp` package.

## Installation

```bash
pip install llama-index-tools-mcp
```

## Basic Usage

The most common usage will be converting an MCP server into a list of `llama-index` tool definitions:

```python
from llama_index.tools.mcp import BasicMCPClient, McpToolSpec

# Connect to MCP server
mcp_client = BasicMCPClient("http://127.0.0.1:8000/sse")
mcp_tool_spec = McpToolSpec(client=mcp_client)

# Get tools
tools = await mcp_tool_spec.to_tool_list_async()
```

## Call selected tools over Streamable HTTP

Use `allowed_tools` to select tools by name, then call them directly with
`acall` to check the workflow before adding an agent. This example searches
AI Science Tracker and passes the first matching ID to a second tool.
Both tools return JSON in the first MCP text block.

```python
import json

from llama_index.tools.mcp import BasicMCPClient, McpToolSpec


async def read_claim(endpoint):
    spec = McpToolSpec(
        client=BasicMCPClient(endpoint),
        allowed_tools=["search_ai_safety", "get_ai_safety_claim"],
    )
    selected = await spec.to_tool_list_async()
    tools = {tool.metadata.name: tool for tool in selected}
    search = await tools["search_ai_safety"].acall(topic="Education", limit=1)
    page = json.loads(search.raw_output.content[0].text)
    if not page["results"]:
        return None
    claim_id = page["results"][0]["claim_id"]
    result = await tools["get_ai_safety_claim"].acall(claim_id=claim_id)
    return json.loads(result.raw_output.content[0].text)


claim = await read_claim("https://mcp.aisciencetracker.org/mcp")
if claim:
    print(claim["url"], claim["source_locator"], claim["limitation"])
```

The output identifies the original paper, where to find the evidence and a
limitation of the finding. The returned record also includes the catalog
entry in `citation_url` and the snapshot identifier in `snapshot_sha256`.

## Using with Agents

Once you have a list of tools, you can plug this into any existing agent:

```python
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.llms.openai import OpenAI

agent = FunctionAgent(
    tools=tools,
    llm=OpenAI(model="gpt-5-mini"),
    system_prompt="You are a helpful assistant.",
)

response = await agent.run("Your query here")
```

You can read more about agents in the [Agents Guide](/python/framework/understanding/agent).

## Connection Types

The `BasicMCPClient` supports multiple transport methods:

```python
# Server-Sent Events
sse_client = BasicMCPClient("https://example.com/sse")

# Streamable HTTP
http_client = BasicMCPClient("https://example.com/mcp")

# Local process
local_client = BasicMCPClient("python", args=["server.py"])
```

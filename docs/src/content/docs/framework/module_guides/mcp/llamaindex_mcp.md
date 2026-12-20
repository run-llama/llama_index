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

### Custom HTTP Headers

Pass an optional `headers` mapping to `BasicMCPClient` for HTTP authentication or a descriptive user agent when a server requires one. Keep real credentials out of source code.

```python
http_client = BasicMCPClient(
    "https://example.com/mcp",
    headers={
        "Authorization": "Bearer <your-token>",
        "User-Agent": "my-llm-app/1.0",
    },
)
```

### Try a Public Streamable HTTP Server

Health Vietnam operates a public, read-only Streamable HTTP server that does not require an API key. It can be used to try `to_tool_list_async()` without starting a local MCP server. As with any third-party service, review its content and usage policies before use.

```python
public_client = BasicMCPClient("https://healthvietnam.com/mcp")
public_tool_spec = McpToolSpec(client=public_client)
public_tools = await public_tool_spec.to_tool_list_async()
```

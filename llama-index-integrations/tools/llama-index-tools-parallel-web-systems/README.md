# Parallel AI Tool

This tool provides integration between LlamaIndex and [Parallel AI](https://parallel.ai/)'s Search and Extract APIs, enabling LLM agents to perform web research and content extraction.

- **Search API**: Returns structured, compressed excerpts from web search results optimized for LLM consumption
- **Extract API**: Converts public URLs into clean, LLM-optimized markdown including JavaScript-heavy pages and PDFs

## Installation

```bash
pip install llama-index-tools-parallel-web-systems
```

## Setup

Set `PARALLEL_API_KEY` to your [Parallel API key](https://platform.parallel.ai/). Run the examples in a notebook or inside an async function.

## Optional agent example

Install `llama-index-llms-openai` and set `OPENAI_API_KEY` to run this example. The Search and Extract examples below only need the Parallel package and API key.

```python
import os

from llama_index.tools.parallel_web_systems import ParallelWebSystemsToolSpec
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.llms.openai import OpenAI

parallel_tool = ParallelWebSystemsToolSpec(
    api_key=os.environ["PARALLEL_API_KEY"]
)

# Create an agent with the tool
agent = FunctionAgent(
    tools=parallel_tool.to_tool_list(),
    llm=OpenAI(model="gpt-4o"),
)

# Use the agent to perform web research
response = await agent.run("What was the GDP of France in 2023?")
print(response)
```

## Available Functions

### `search`

Search the web using Parallel AI's Search API. Returns structured excerpts optimized for LLM consumption.

**Parameters:**

- `objective` (str, optional): Natural-language description of what to search for
- `search_queries` (list[str], optional): Up to five distinct keyword queries of at most 200 characters each
- `max_results` (int): Maximum results to return (default 10, capped at 20)
- `mode` (str, optional): `fast` by default, `advanced` for complex queries, `basic` for longer excerpts, or `turbo` for low latency
- `excerpts` (dict, optional): Use `max_chars_total` for the API's overall excerpt budget. The tool applies `max_chars_per_result` locally to each document's text.
- `source_policy` (dict, optional): Domain and date preferences
- `fetch_policy` (dict, optional): Search uses the index by default. Set `max_age_seconds` to request fresher pages.

Pass an objective, keyword queries, or both. If you supply only an objective, the tool uses its first 200 characters as the query. The [v1 migration guide](https://docs.parallel.ai/search/search-migration-guide) maps `one-shot` to `fast` and `agentic` to `advanced`. Both older names still work.

**Example:**

```python
import os

from llama_index.tools.parallel_web_systems import ParallelWebSystemsToolSpec

parallel_tool = ParallelWebSystemsToolSpec(
    api_key=os.environ["PARALLEL_API_KEY"]
)

# Search with an objective
results = await parallel_tool.search(
    objective="What are the latest developments in renewable energy?",
    max_results=5,
    search_queries=["solar energy research", "wind power technology"],
    mode="fast",
)

for doc in results:
    print(f"Title: {doc.metadata.get('title')}")
    print(f"URL: {doc.metadata.get('url')}")
    print(f"Excerpts: {doc.text[:300]}...")
    print("---")

# Search with specific queries
results = await parallel_tool.search(
    search_queries=["solar power 2024", "wind energy statistics"],
    max_results=8,
    mode="advanced",
)
```

### `extract`

Extract clean, structured content from web pages using Parallel AI's Extract API.

**Parameters:**

- `urls` (list[str]): Up to 20 public URLs
- `objective` (str, optional): Natural language objective to focus extraction
- `search_queries` (list[str], optional): Specific keyword queries to focus extraction
- `excerpts` (bool | dict): Defaults to `True`. Set `max_chars_total` or `max_chars_per_result` in a dict to limit excerpts. With `full_content=True`, set `excerpts=False` to omit excerpts from document metadata.
- `full_content` (bool | dict): Include full page content (default: False)
- `fetch_policy` (dict, optional): Extract can fetch live pages by default. Set `max_age_seconds` to control cache age.

**Example:**

```python
import os

from llama_index.tools.parallel_web_systems import ParallelWebSystemsToolSpec

parallel_tool = ParallelWebSystemsToolSpec(
    api_key=os.environ["PARALLEL_API_KEY"]
)

# Extract content focused on a specific objective
results = await parallel_tool.extract(
    urls=["https://en.wikipedia.org/wiki/Artificial_intelligence"],
    objective="What are the main applications and ethical concerns of AI?",
    excerpts={"max_chars_per_result": 2000},
)

for doc in results:
    print(f"Title: {doc.metadata.get('title')}")
    print(f"Content: {doc.text[:500]}...")

# Extract full content from multiple URLs
results = await parallel_tool.extract(
    urls=[
        "https://peps.python.org/pep-0723/",
        "https://peps.python.org/pep-0621/",
    ],
    full_content=True,
    excerpts=False,
)
```

## Error Handling

Calling `search` without an objective or queries raises `ValueError`. If an HTTP request fails, the tool prints an error and returns an empty list.

Extract can return both successful documents and errors. Check `error_type` before using a document's text.

```python
results = await parallel_tool.extract(
    urls=[
        "https://peps.python.org/pep-0723/",
        "https://httpbin.org/status/404",
    ]
)
for doc in results:
    if doc.metadata.get("error_type"):
        print(f"Failed: {doc.metadata['url']} - {doc.text}")
```

## License

MIT

# LlamaIndex Tools Integration: Context.dev

This package provides a LlamaIndex `BaseToolSpec` integration for [Context.dev](https://context.dev), giving agents real-time web search and webpage scraping tools.

## Installation

```bash
pip install llama-index-tools-context
```

## Usage

```python
import os
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.llms.openai import OpenAI
from llama_index.tools.context import ContextToolSpec

context_tool = ContextToolSpec(api_key=os.environ["CONTEXT_API_KEY"])
agent = FunctionAgent(
    tools=context_tool.to_tool_list(),
    llm=OpenAI(model="gpt-4.1"),
)

# Run search or scrape
docs = context_tool.search("latest AI agent benchmarks", num_results=5)
page = context_tool.scrape("https://context.dev")
```

### Available Functions

- `search(query, num_results=5, search_type=None, include_domains=None, exclude_domains=None)`: Search the web via `POST https://api.context.dev/v1/search`.
- `scrape(url, format="markdown")`: Scrape a URL into clean markdown or text via `POST https://api.context.dev/v1/web/scrape`.

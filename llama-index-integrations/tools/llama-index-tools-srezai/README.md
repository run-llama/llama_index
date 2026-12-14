# llama-index-tools-srezai

LlamaIndex tools for [srezAI](https://srezai.ru) web access: web search, page reading
as clean Markdown, structured extraction and answer search with sources.

## Installation

```bash
pip install llama-index-tools-srezai
```

## Usage

```python
import os
from llama_index.tools.srezai import SrezAIToolSpec
from llama_index.core.agent import ReActAgent
from llama_index.llms.openai import OpenAI

spec = SrezAIToolSpec(api_key=os.environ["SREZAI_API_KEY"])
agent = ReActAgent.from_tools(spec.to_tool_list(), llm=OpenAI(model="gpt-4o"))
agent.chat("What changed in the MCP spec this month?")
```

The key can be omitted if `SREZAI_API_KEY` is set in the environment.

## Tools

| Tool | What it does | Cost |
|---|---|---|
| `search` | web search across dozens of engines | 1 credit |
| `read_url` | page as clean Markdown, PDF and Office supported | 1 credit |
| `read_urls` | up to 10 pages in one call | 1 credit per page |
| `extract` | 2-5 fields from a page by a short schema | 2 credits per page |
| `answer_search` | answer with sources and relevance | 3-10 credits |
| `transcript` | video transcript with timecodes | 15 credits |

1 credit = 0.10 RUB. See [pricing](https://srezai.ru/pricing) and [docs](https://srezai.ru/docs).

# SerpApi Search Tool

`SerpApiToolSpec` searches the web using [SerpApi](https://serpapi.com/) and returns organic results as LlamaIndex documents.

## Usage

Install `llama-index-tools-serpapi` and set `SERPAPI_API_KEY` with a key from the [SerpApi dashboard](https://serpapi.com/dashboard), or pass it to the constructor.

```python
from llama_index.tools.serpapi import SerpApiToolSpec

search = SerpApiToolSpec()
documents = search.search("LlamaIndex ToolSpec", num_results=3, hl="en")
```

Google is the default engine. Pass `engine` to the constructor or to `search` to use another SerpApi engine that accepts `q` and returns `organic_results`. Each document contains the snippet (or title) and metadata for its URL, title, position, and engine. Use `search.to_tool_list()` to pass the search tool to an agent.

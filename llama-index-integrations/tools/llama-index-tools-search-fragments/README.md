# Search Fragments Tool

[Search Fragments](https://searchfragments.com) is a verdict engine for AI agents and the people who use them. Cross-check answers and research all in one place: ask a question or drop in a document, and Search Fragments checks it against every AI and source, and tells you what's supported, what's worth chasing, and what can't be found.

**Free. No API key.**

Tools in this spec:

| Tool | Use it for | Returns |
|---|---|---|
| `scan_document` | Checking a whole document, AI answer or reference list | Each point with Found / Leads / Contradicted / Not reachable, and sources |
| `verify_claim` | Checking one claim or citation | supported / partially_supported / insufficient_evidence / unsupported, with quotes |
| `resolve_fragment` | Finding something half-remembered (a paper, film, song, book, person, event) from vague clues | A sourced answer, leads to follow, or not reachable |
| `gate_probe` | A few-second first look at a half-remembered question, and checking the model's own guess | QUICK_LOOKUP / NEEDS_FULL_JOB / NOT_WORTH_IT |

Not reachable means the search reached nothing to continue from; it is not a claim that the thing does not exist.

## Installation

```bash
pip install llama-index-tools-search-fragments
```

## Usage

```python
from llama_index.tools.search_fragments import SearchFragmentsToolSpec
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.llms.openai import OpenAI

tools = SearchFragmentsToolSpec().to_tool_list()

agent = FunctionAgent(
    tools=tools,
    llm=OpenAI(model="gpt-4.1"),
    system_prompt="Before you state a fact, check it with Search Fragments and cite its sources.",
)

print(
    await agent.run(
        "Find the study where hospital patients whose window looked out on trees "
        "recovered faster after surgery, published in Science in the early 80s."
    )
)
```

Check a document an AI wrote before you use it:

```python
spec = SearchFragmentsToolSpec()
print(spec.scan_document(document=open("draft.md").read()))
```

The tools call the public endpoint `https://searchfragments.com/api/mcp`. Pass `endpoint=` or `token=` to `SearchFragmentsToolSpec` to change it.

This tool spec is built on the [searchfragments](https://pypi.org/project/searchfragments/) Python package. A ready-to-clone starter is at [Searchfragments/fact-check-agent](https://github.com/Searchfragments/fact-check-agent).

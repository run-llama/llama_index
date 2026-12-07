---
title: Company Research with Call402 (Pay-Per-Call MCP Tools)
---

Call402 is a hosted MCP server (with a matching REST API) that gives agents 38 data tools on a pay-per-call basis — no subscription and no monthly minimum. Calls are paid from prepaid credit or per call with x402, **debits land only on successful calls**, and every paid call returns a signed receipt you can verify.

This example builds a small company-research pass over a single domain. It hires four Call402 tools and prints a short brief:

| Tool | What it returns | List price |
| --- | --- | --- |
| `company_profile` | Company name, industry and description for a domain | $0.01 |
| `hiring_summary` | A summary of the company's current hiring | $0.02 |
| `seo_audit` | On-page SEO audit of one URL | $0.01 |
| `website_clean_text` | Clean readable text of a web page, boilerplate removed | $0.005 |

One full pass costs about **$0.045**. The live price list for all 38 tools is at [call402.dev/tools](https://call402.dev/tools).

## Get a key

Claim the free $5 starter credit (no card) at [call402.dev/pricing](https://call402.dev/pricing), then set your key:

```bash
export CALL402_API_KEY=<your key>
```

## Option A: use the tools over MCP

Call402's MCP endpoint is `https://api.call402.dev/mcp`. With `llama-index-tools-mcp`, pass your key as a header through a custom HTTP client and filter the tool list down to the four research tools:

```bash
pip install llama-index-tools-mcp llama-index-llms-openai
```

```python
import os

import httpx
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.llms.openai import OpenAI
from llama_index.tools.mcp import BasicMCPClient, McpToolSpec

http_client = httpx.AsyncClient(headers={"X-API-Key": os.environ["CALL402_API_KEY"]})
mcp_client = BasicMCPClient("https://api.call402.dev/mcp", http_client=http_client)
tool_spec = McpToolSpec(
    client=mcp_client,
    allowed_tools=["company_profile", "hiring_summary", "seo_audit", "website_clean_text"],
)
tools = await tool_spec.to_tool_list_async()

agent = FunctionAgent(
    tools=tools,
    llm=OpenAI(model="gpt-5-mini"),
    system_prompt="You research companies using the Call402 tools and summarise what you find.",
)
response = await agent.run("Research stripe.com: what does the company do, is it hiring, and how is its homepage set up for SEO?")
```

## Option B: the runnable script (REST + FunctionTool)

The same four tools wrapped as plain `FunctionTool`s over the REST API, with a budget cap and receipt verification, live in the Call402 examples repo: [llamaindex_research_agent.py](https://github.com/steadyscrape/call402-mcp/blob/main/examples/llamaindex_research_agent.py). The core of it:

```python
import os

import httpx
from llama_index.core.tools import FunctionTool

API = "https://api.call402.dev"
ROUTES = {
    "company_profile": "/v1/company-profile",
    "hiring_summary": "/v1/hiring-summary",
    "seo_audit": "/v1/seo-audit",
    "website_clean_text": "/v1/website-clean-text",
}

http = httpx.Client(
    timeout=120,
    headers={"X-API-Key": os.environ["CALL402_API_KEY"]},
)


def company_profile(domain: str) -> dict:
    """Company profile for a website domain (name, industry, description)."""
    return http.post(f"{API}{ROUTES['company_profile']}", json={"domain": domain}).json()


def hiring_summary(company: str) -> dict:
    """Summary of a company's current hiring (open roles, teams, trends)."""
    return http.post(f"{API}{ROUTES['hiring_summary']}", json={"company": company}).json()


def seo_audit(url: str) -> dict:
    """On-page SEO audit of one URL (title, meta, headings, issues)."""
    return http.post(f"{API}{ROUTES['seo_audit']}", json={"url": url}).json()


def website_clean_text(url: str, max_chars: int = 4000) -> dict:
    """Clean readable text of a web page, boilerplate removed."""
    return http.post(
        f"{API}{ROUTES['website_clean_text']}", json={"url": url, "max_chars": max_chars}
    ).json()


tools = [
    FunctionTool.from_defaults(fn=f)
    for f in (company_profile, hiring_summary, seo_audit, website_clean_text)
]
```

Run the full script with no key and no wallet set and it is a **dry run**: each call comes back with its HTTP 402 price quote and nothing is charged. Set `CALL402_API_KEY` (or a Base wallet key for x402 payment, as the script's header describes) and the same run goes live for about $0.045:

```bash
pip install llama-index-core httpx
python llamaindex_research_agent.py stripe.com --budget 0.20
```

Each paid response carries a signed receipt; the script verifies every one against `POST /v1/receipts/verify` and tracks the running spend against the live price list, stopping before it passes the `--budget` cap.

## Notes

- Failed, empty, invalid and timed-out calls are never charged — debits land only on success.
- Prefer the MCP route (Option A) when an agent should discover and choose tools itself; prefer the script (Option B) when you want a fixed, budgeted research pass with verified receipts.
- Call402 also offers an OAuth connect flow for MCP clients at `https://api.call402.dev/mcp/connect`.

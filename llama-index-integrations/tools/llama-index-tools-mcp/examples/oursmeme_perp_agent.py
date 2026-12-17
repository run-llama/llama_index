"""LlamaIndex MCP example: BNB Chain Pyth perpetual markets via OursMeme MCP.

Connects LlamaIndex's ``BasicMCPClient`` and ``McpToolSpec`` to the public
Streamable HTTP MCP server at ``https://devapi.ours.meme/api/mcp`` (BNB Chain
Testnet, ``chainId: 97``; no API key required).

By default this script restricts ``allowed_tools`` to read-only market, price,
and protocol-rule queries covering 11 Pyth feeds (BTC, ETH, XAU, XAG, BNB, SOL,
XRP, DOGE, HYPE, TRX, PYTH) and the 0.02% OI-balancing / 0.035% standard fee
schedule. Set ``OURSMEME_ALLOW_UNSIGNED_BUILDERS=1`` only if you also want the
agent to preview non-custodial unsigned EVM transaction calldata (which is
never signed or broadcast by the server).

Usage:
    pip install llama-index-core llama-index-llms-openai llama-index-tools-mcp
    export OPENAI_API_KEY="sk-..."
    python oursmeme_perp_agent.py
"""

import asyncio
import os

from llama_index.core.agent.workflow import FunctionAgent
from llama_index.llms.openai import OpenAI
from llama_index.tools.mcp import BasicMCPClient, McpToolSpec

OURSMEME_MCP_URL = os.environ.get(
    "OURSMEME_MCP_URL", "https://devapi.ours.meme/api/mcp"
)

READ_ONLY_TOOLS = [
    "get_rules",
    "get_overview",
    "list_markets",
    "get_market",
    "get_price",
    "get_market_positions",
    "get_lp_history",
    "get_account",
]

UNSIGNED_TX_BUILDERS = [
    "build_open_position",
    "build_close_position",
    "build_deposit_lp",
    "build_withdraw_lp",
]


async def main() -> None:
    allowed_tools = list(READ_ONLY_TOOLS)
    if os.environ.get("OURSMEME_ALLOW_UNSIGNED_BUILDERS") == "1":
        allowed_tools.extend(UNSIGNED_TX_BUILDERS)

    mcp_client = BasicMCPClient(OURSMEME_MCP_URL)
    mcp_tool_spec = McpToolSpec(
        client=mcp_client,
        allowed_tools=allowed_tools,
    )

    tools = await mcp_tool_spec.to_tool_list_async()
    print(f"Loaded {len(tools)} OursMeme MCP tools from {OURSMEME_MCP_URL}")

    agent = FunctionAgent(
        name="OursMemePerpResearchAgent",
        description=(
            "Inspects live Pyth perpetual quotes, open-interest skew, hourly "
            "funding rates, and 0.02% OI-balancing fee eligibility on BNB Chain "
            "Testnet without handling private keys."
        ),
        tools=tools,
        llm=OpenAI(model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini")),
    )

    prompt = (
        "List the active BTC, ETH, and 24/7 Gold (XAU) perpetual markets on "
        "OursMeme, report each market's long open-interest percentage and "
        "hourly funding rate, and identify which side qualifies for the 0.02% "
        "OI-balancing fee tier."
    )
    response = await agent.run(prompt)
    print(response)


if __name__ == "__main__":
    asyncio.run(main())

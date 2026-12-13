# Streamable HTTP MCP Example (`battle.training`)

This example (`examples/battle_training_mcp.py`) demonstrates a fail-closed
Streamable HTTP MCP integration using `BasicMCPClient` and `McpToolSpec`
against the public endpoint `https://api.battle.training/mcp`.

## What It Demonstrates

1. **Strict HTTPS Endpoint Validation (`validate_mcp_url`)**: Enforces
   `https://`, rejects embedded credentials, URL fragments, control characters,
   raw IP literals (including IPv4-mapped IPv6), and local/internal hostnames,
   with an explicit `--allow-insecure-local` opt-in for loopback test servers.
2. **Hardened Streamable HTTP Transport (`create_battle_training_client`)**:
   Passes a custom `httpx2.AsyncClient` (`verify=True`,
   `follow_redirects=False`, explicit timeouts) to `BasicMCPClient`. When
   `BATTLE_TRAINING_API_KEY` is set, credentials are attached exclusively via
   the `Authorization: Bearer` header instead of LLM tool arguments.
3. **Fail-Closed Least-Privilege Tooling (`McpToolSpec`)**:
   - Enables the 12 public read-only tools by default via `allowed_tools`.
   - Exposes `whoami` only when `BATTLE_TRAINING_API_KEY` is set.
   - Gates the 7 non-financial mutating tools behind `--enable-write-tools`.
   - Permanently excludes and refuses `set_payout_wallet` and any unrecognized
     remote tools.
   - Strips the remote `key` field from every tool's Pydantic schema using
     `McpToolSpec.remove_model_fields` and supports default theater binding via
     `partial_params_by_tool`.
4. **Deterministic Controller Preflight & Upload Gate**:
   - Registers a local `FunctionTool` (`validate_battle_controller`) that runs
     comment- and string-aware JavaScript checks (262,144-byte cap, `tick(...)`
     entry point, forbidden isolated-VM host APIs, Season 3 Armor
     `terrainSpeed` check).
   - Wraps `upload_version` behind `ControllerUploadGate`, denying any upload
     whose exact `source` SHA-256 digest did not pass local preflight in the
     current session.

## Keyless Live Probe (No LLM API Key Needed)

From `llama-index-integrations/tools/llama-index-tools-mcp`:

```bash
uv run python examples/battle_training_mcp.py --probe --validate-starter armor
```

All four theaters are supported (`armor`, `sub`, `air`, `space`).

## Running with `FunctionAgent`

Install an LLM provider package (for example `llama-index-llms-openai`) and set
`OPENAI_API_KEY`:

```bash
export OPENAI_API_KEY="your-openai-key"
# Optional: enable authenticated reads (whoami) or --enable-write-tools
# export BATTLE_TRAINING_API_KEY="your-battle-training-key"

uv run python examples/battle_training_mcp.py \
  --theater armor \
  --prompt "Inspect the public ladder and summarize live matches."
```

## Offline Unit Tests

```bash
uv run pytest tests/test_battle_training_example.py -v
```

All tests patch `socket.socket` and `socket.create_connection` to guarantee
deterministic offline execution with zero external network traffic.

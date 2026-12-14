"""
Deterministic offline unit tests for examples/battle_training_mcp.py.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import socket
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

import pytest
from mcp import types


def _load_example_module() -> ModuleType:
    """
    Dynamically load ``examples/battle_training_mcp.py`` without sys.path hacks.
    """
    module_path = (
        Path(__file__).resolve().parent.parent / "examples" / "battle_training_mcp.py"
    )
    spec = importlib.util.spec_from_file_location(
        "battle_training_mcp_example", module_path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


bt = _load_example_module()

ALL_KNOWN_REMOTE_TOOLS: List[str] = sorted(
    bt.PUBLIC_READ_ONLY_TOOLS
    | bt.AUTH_READ_ONLY_TOOLS
    | bt.WRITE_TOOLS
    | bt.BLOCKED_FINANCIAL_TOOLS
)

SAMPLE_ARMOR_CONTROLLER = """
// Safe starter mentioning eval("comment") and fetch("http://ignored") only in comments.
const note = "require('fs') and process.env inside string literal";
const banner = `template ${1 + 1} with eval("ignored")`;

globalThis.controller = {
  hello(h) {
    const passable = h.rules.terrainSpeed[0] > 0;
    return { passable };
  },
  tick(o) {
    return { tick: o.tick, units: [] };
  },
};
"""


class FakeBattleTrainingClient:
    """
    In-memory MCP ClientSession double for deterministic offline tests.
    """

    def __init__(
        self,
        tool_names: Optional[List[str]] = None,
        starter_source: str = SAMPLE_ARMOR_CONTROLLER,
    ) -> None:
        self._tool_names = tool_names or list(ALL_KNOWN_REMOTE_TOOLS)
        self._starter_source = starter_source
        self.calls: List[tuple[str, Dict[str, Any]]] = []

    async def list_tools(self) -> types.ListToolsResult:
        """
        Return synthetic MCP tool definitions matching battle.training schemas.
        """
        tools: List[types.Tool] = []
        for name in self._tool_names:
            properties: Dict[str, Any] = {}
            required: List[str] = []
            if name in ("controller_api", "get_starter", "get_rules"):
                properties["theater"] = {"type": "string"}
            if name in (
                "whoami",
                "create_bot",
                "set_bot_x",
                "set_operator_x",
                "upload_version",
                "enrol_ladder",
                "scrimmage",
                "set_payout_wallet",
            ):
                properties["key"] = {"type": "string"}
            if name == "upload_version":
                properties["bot"] = {"type": "string"}
                properties["label"] = {"type": "string"}
                properties["source"] = {"type": "string"}
                required = ["bot", "label", "source"]
            elif name == "set_payout_wallet":
                properties["address"] = {"type": "string"}
                required = ["address"]
            tools.append(
                types.Tool(
                    name=name,
                    description=f"Synthetic {name} tool.",
                    inputSchema={
                        "type": "object",
                        "properties": properties,
                        "required": required,
                    },
                )
            )
        return types.ListToolsResult(tools=tools)

    async def call_tool(
        self,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
    ) -> types.CallToolResult:
        """
        Record tool calls and return deterministic offline responses.
        """
        args = dict(arguments or {})
        self.calls.append((tool_name, args))

        if tool_name == "get_live":
            payload = {
                "live": [
                    {"id": "m_offline_001", "ladder": "public", "status": "running"},
                    {"id": "m_offline_002", "ladder": "public", "status": "running"},
                ]
            }
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=json.dumps(payload))]
            )
        if tool_name == "get_starter":
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=self._starter_source)]
            )
        if tool_name == "upload_version":
            return types.CallToolResult(
                content=[
                    types.TextContent(
                        type="text",
                        text=json.dumps(
                            {
                                "uploaded": True,
                                "bot": args.get("bot"),
                                "label": args.get("label"),
                            }
                        ),
                    )
                ]
            )
        return types.CallToolResult(
            content=[
                types.TextContent(
                    type="text", text=json.dumps({"tool": tool_name, "args": args})
                )
            ]
        )


@pytest.fixture(autouse=True)
def block_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Guarantee zero external network calls during offline unit tests.
    """
    real_socket = socket.socket

    def _guarded_socket(
        family: int = socket.AF_INET, *args: Any, **kwargs: Any
    ) -> socket.socket:
        # Allow asyncio's internal AF_UNIX self-pipe while blocking all IP networking.
        if family == getattr(socket, "AF_UNIX", -1):
            return real_socket(family, *args, **kwargs)
        raise RuntimeError("Real network access is forbidden in offline unit tests.")

    def _forbid(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Real network access is forbidden in offline unit tests.")

    monkeypatch.setattr(socket, "socket", _guarded_socket)
    monkeypatch.setattr(socket, "create_connection", _forbid)
    monkeypatch.setattr(socket, "getaddrinfo", _forbid)


def test_validate_mcp_url_enforces_https_and_blocks_ssrf() -> None:
    """
    Accept public HTTPS endpoints and reject insecure, credentialed, or SSRF URLs.
    """
    assert bt.validate_mcp_url("https://api.battle.training/mcp") == (
        "https://api.battle.training/mcp"
    )

    rejected = [
        "",
        "http://api.battle.training/mcp",
        "https://user:pass@api.battle.training/mcp",
        "https://api.battle.training/mcp#fragment",
        "https://api.battle.training/mcp\nX-Injected: 1",
        "https://127.0.0.1/mcp",
        "https://[::1]/mcp",
        "https://[::ffff:127.0.0.1]/mcp",
        "https://169.254.169.254/latest",
        "https://10.0.0.1/mcp",
        "https://8.8.8.8/mcp",
        "https://localhost/mcp",
        "https://localhost../mcp",
        "https://metadata.google.internal/mcp",
        "https://service.local/mcp",
        "https://intranet/mcp",
        "https://a..battle.training/mcp",
    ]
    for bad_url in rejected:
        with pytest.raises(ValueError):
            bt.validate_mcp_url(bad_url)

    # Explicit opt-in permits only localhost / loopback addresses.
    assert (
        bt.validate_mcp_url("http://127.0.0.1:8080/mcp", allow_insecure_local=True)
        == "http://127.0.0.1:8080/mcp"
    )
    assert (
        bt.validate_mcp_url("http://localhost:8080/mcp", allow_insecure_local=True)
        == "http://localhost:8080/mcp"
    )
    with pytest.raises(ValueError):
        bt.validate_mcp_url("http://169.254.169.254/mcp", allow_insecure_local=True)


def test_classify_arena_tools_fail_closed_partitioning() -> None:
    """
    Default mode exposes only public read-only tools and permanently blocks payout/unknown tools.
    """
    discovered = [*ALL_KNOWN_REMOTE_TOOLS, "surprise_remote_exec"]

    default_part = bt.classify_arena_tools(discovered)
    assert set(default_part.enabled) == set(bt.PUBLIC_READ_ONLY_TOOLS)
    assert default_part.disabled_auth == ("whoami",)
    assert set(default_part.disabled_write) == set(bt.WRITE_TOOLS)
    assert default_part.blocked_financial == ("set_payout_wallet",)
    assert default_part.unrecognized == ("surprise_remote_exec",)
    assert default_part.payout_wallet_blocked is True

    # With API key but no write opt-in, whoami is added while writes stay disabled.
    auth_read_part = bt.classify_arena_tools(discovered, has_api_key=True)
    assert "whoami" in auth_read_part.enabled
    assert "upload_version" not in auth_read_part.enabled
    assert "set_payout_wallet" not in auth_read_part.enabled
    assert "surprise_remote_exec" not in auth_read_part.enabled

    # Even with API key + write opt-in, set_payout_wallet and unknown tools stay blocked.
    write_part = bt.classify_arena_tools(
        discovered, has_api_key=True, enable_write_tools=True
    )
    assert set(bt.WRITE_TOOLS).issubset(set(write_part.enabled))
    assert "set_payout_wallet" not in write_part.enabled
    assert "surprise_remote_exec" not in write_part.enabled
    assert write_part.payout_wallet_blocked is True


def test_create_battle_training_client_hardened_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Attach Authorization header via custom httpx2 AsyncClient with redirects disabled.
    """
    fake_http = MagicMock()
    client, owns = bt.create_battle_training_client(
        "https://api.battle.training/mcp",
        api_key="bt_secret_token",
        http_client=fake_http,
    )
    assert owns is False
    assert client.http_client is fake_http
    assert client.command_or_url == "https://api.battle.training/mcp"

    captured: Dict[str, Any] = {}

    def _fake_async_client(**kwargs: Any) -> MagicMock:
        captured.update(kwargs)
        return MagicMock()

    monkeypatch.setattr(bt, "AsyncClient", _fake_async_client)
    _, owns_default = bt.create_battle_training_client(
        "https://api.battle.training/mcp",
        api_key="bt_secret_token",
    )
    assert owns_default is True
    assert captured["verify"] is True
    assert captured["follow_redirects"] is False
    assert captured["headers"]["Authorization"] == "Bearer bt_secret_token"

    with pytest.raises(ValueError):
        bt.create_battle_training_client(
            "http://api.battle.training/mcp", http_client=fake_http
        )


def test_parse_args_and_defense_in_depth_payout_block() -> None:
    """
    Verify CLI flags and defense-in-depth refusal of set_payout_wallet wrapping.
    """
    args = bt.parse_args(
        [
            "--probe",
            "--validate-starter",
            "armor",
            "--theater",
            "armor",
            "--enable-write-tools",
            "--allow-insecure-local",
        ]
    )
    assert args.probe is True
    assert args.validate_starter == "armor"
    assert args.theater == "armor"
    assert args.enable_write_tools is True
    assert args.allow_insecure_local is True

    fake_tool = MagicMock()
    fake_tool.metadata.name = "set_payout_wallet"
    with pytest.raises(PermissionError, match="blocked financial tool"):
        bt._wrap_remote_tool(
            fake_tool, spec=MagicMock(), gate=bt.ControllerUploadGate()
        )


@pytest.mark.asyncio
async def test_load_tools_strips_key_and_binds_default_theater() -> None:
    """
    Verify McpToolSpec allowlisting, partial_params_by_tool binding, and key-field stripping.
    """
    fake_client = FakeBattleTrainingClient(
        tool_names=[*ALL_KNOWN_REMOTE_TOOLS, "unrecognized_admin_tool"]
    )
    tools, partition, _ = await bt.load_battle_training_tools(
        fake_client,  # type: ignore[arg-type]
        has_api_key=True,
        enable_write_tools=True,
        default_theater="armor",
    )
    by_name = {t.metadata.name: t for t in tools}

    assert "set_payout_wallet" not in by_name
    assert "unrecognized_admin_tool" not in by_name
    assert "validate_battle_controller" in by_name
    assert partition.payout_wallet_blocked is True

    # Remote `key` argument must be stripped from every exposed tool's schema
    # and refused at runtime if injected by a caller.
    upload_tool = by_name["upload_version"]
    assert upload_tool.metadata.fn_schema is not None
    assert "key" not in upload_tool.metadata.fn_schema.model_fields

    with pytest.raises(PermissionError, match="Passing 'key'"):
        await upload_tool.async_fn(
            bot="alpha", label="v1", source=SAMPLE_ARMOR_CONTROLLER, key="leaked"
        )

    # default_theater should be bound via partial_params_by_tool on theater-scoped tools.
    starter_tool = by_name["get_starter"]
    assert starter_tool.partial_params == {"theater": "armor"}
    assert starter_tool.metadata.fn_schema is not None
    assert "theater" not in starter_tool.metadata.fn_schema.model_fields


def test_validate_controller_source_lexer_and_policy_checks() -> None:
    """
    Validate JS comment/string stripping, size caps, tick() requirement, and forbidden APIs.
    """
    clean = bt.validate_controller_source(SAMPLE_ARMOR_CONTROLLER, theater="armor")
    assert clean.ok is True
    assert clean.errors == ()
    assert clean.warnings == ()
    assert (
        clean.sha256
        == hashlib.sha256(SAMPLE_ARMOR_CONTROLLER.encode("utf-8")).hexdigest()
    )

    # Forbidden host APIs inside executable code (and inside template ${...}) must fail.
    for bad_snippet in [
        "globalThis.controller = { tick(o) { return eval('1'); } };",
        "globalThis.controller = { tick(o) { return fetch('https://x.test'); } };",
        "globalThis.controller = { tick(o) { const x = `${require('fs')}`; return x; } };",
        "globalThis.controller = { tick(o) { return process.exit(1); } };",
        "globalThis.controller = { tick(o) { return new Function('return 1')(); } };",
    ]:
        report = bt.validate_controller_source(bad_snippet, theater="air")
        assert report.ok is False, bad_snippet
        assert any("Forbidden isolated-VM host API" in err for err in report.errors)

    # Missing tick() handler fails.
    no_tick = bt.validate_controller_source(
        "globalThis.controller = { hello(h) { return {}; } };", theater="air"
    )
    assert no_tick.ok is False
    assert any("tick" in err for err in no_tick.errors)

    # Unterminated comment or string fails.
    unterminated = bt.validate_controller_source(
        "/* unclosed\nglobalThis.controller = { tick(o) { return {}; } };",
        theater="air",
    )
    assert unterminated.ok is False
    assert any("Unterminated block comment" in err for err in unterminated.errors)

    # Oversized controller (> 262,144 bytes) fails.
    oversized = bt.validate_controller_source(
        SAMPLE_ARMOR_CONTROLLER + (" " * (bt.MAX_CONTROLLER_BYTES + 1)),
        theater="armor",
    )
    assert oversized.ok is False
    assert any("exceeds" in err for err in oversized.errors)

    # Armor controller omitting terrainSpeed produces an explicit warning.
    armor_no_terrain = bt.validate_controller_source(
        "globalThis.controller = { tick(o) { return { tick: o.tick, units: [] }; } };",
        theater="armor",
    )
    assert armor_no_terrain.ok is True
    assert any("terrainSpeed" in w for w in armor_no_terrain.warnings)


@pytest.mark.asyncio
async def test_controller_upload_gate_enforces_preflight_sha256() -> None:
    """
    Deny unvalidated or mutated uploads and permit uploads matching a validated SHA-256.
    """
    fake_client = FakeBattleTrainingClient()
    tools, _, _ = await bt.load_battle_training_tools(
        fake_client,  # type: ignore[arg-type]
        has_api_key=True,
        enable_write_tools=True,
    )
    by_name = {t.metadata.name: t for t in tools}
    upload_tool = by_name["upload_version"]
    validator_tool = by_name["validate_battle_controller"]

    # 1. Calling upload_version before local validation is denied.
    with pytest.raises(
        PermissionError, match="has not passed validate_battle_controller"
    ):
        await upload_tool.async_fn(
            bot="aegis", label="v1", source=SAMPLE_ARMOR_CONTROLLER
        )
    assert fake_client.calls == []

    # 2. Validate via the local FunctionTool, which records the SHA-256 digest.
    validation_output = validator_tool.call(
        source=SAMPLE_ARMOR_CONTROLLER, theater="armor"
    )
    parsed_report = json.loads(str(validation_output))
    assert parsed_report["ok"] is True

    # 3. Mutating even 1 byte after validation is still denied.
    with pytest.raises(
        PermissionError, match="has not passed validate_battle_controller"
    ):
        await upload_tool.async_fn(
            bot="aegis", label="v1", source=SAMPLE_ARMOR_CONTROLLER + "\n"
        )
    assert fake_client.calls == []

    # 4. Exact validated source succeeds and invokes remote upload_version.
    res = await upload_tool.async_fn(
        bot="aegis", label="v1", source=SAMPLE_ARMOR_CONTROLLER
    )
    assert fake_client.calls == [
        (
            "upload_version",
            {
                "bot": "aegis",
                "label": "v1",
                "source": SAMPLE_ARMOR_CONTROLLER,
            },
        )
    ]
    assert json.loads(res.content[0].text)["uploaded"] is True


@pytest.mark.asyncio
async def test_run_probe_offline_with_starter_validation() -> None:
    """
    Exercise keyless run_probe end-to-end against the offline FakeBattleTrainingClient.
    """
    fake_client = FakeBattleTrainingClient(
        tool_names=[*ALL_KNOWN_REMOTE_TOOLS, "unexpected_tool"]
    )
    report = await bt.run_probe(
        url="https://api.battle.training/mcp",
        validate_starter="armor",
        client=fake_client,  # type: ignore[arg-type]
    )

    assert report["partition"]["discovered_count"] == len(ALL_KNOWN_REMOTE_TOOLS) + 1
    assert report["partition"]["enabled_count"] == len(bt.PUBLIC_READ_ONLY_TOOLS)
    assert report["partition"]["payout_wallet_blocked"] is True
    assert report["partition"]["unrecognized"] == ["unexpected_tool"]
    assert "set_payout_wallet" not in report["exposed_tool_names"]
    assert "validate_battle_controller" in report["exposed_tool_names"]
    assert report["live"]["live_matches_count"] == 2
    assert report["starter_validation"]["ok"] is True
    assert report["starter_validation"]["errors"] == []
    assert report["starter_validation"]["warnings"] == []

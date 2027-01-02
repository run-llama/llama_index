# CHANGELOG

## [0.4.0] - 2026-12-02

- Require `signnow-mcp-server>=3.1.0,<4` (was `<1`, locked at 0.8.0). 3.x runs on fastmcp 3, so the lock moves off fastmcp 2.14.7 (GHSA-vv7q-7jx5-f767, fixed in fastmcp 3.2.0); `fastmcp>=3.2.0` is now a direct floor.
- Static-token auth now works: the server reads `SIGNNOW_ACCESS_TOKEN` / `SIGNNOW_API_KEY`, never `SIGNNOW_TOKEN`. Both are now forwarded, and `SIGNNOW_TOKEN` is passed on as `SIGNNOW_ACCESS_TOKEN`.
- Client-credentials auth (`SIGNNOW_CLIENT_ID` + `SIGNNOW_CLIENT_SECRET`) is now forwarded and accepted.

## [0.1.0] - 2025-10-09

- Initial changelog added.
- Expose SignNow MCP server tools as FunctionTool.

"""EveryInfra tool specification for LlamaIndex."""

from __future__ import annotations

import json
import os
import time
import uuid
from typing import Any, Dict, List, Optional

import httpx
from llama_index.core.tools.tool_spec.base import BaseToolSpec

DEFAULT_BASE_URL = "https://api.everyinfra.com"
TRANSCRIPT_ACTIONS: Dict[str, str] = {
    "youtube": "transcript",
    "tiktok": "transcript",
    "douyin": "transcript",
    "bilibili": "subtitles",
    "twitter": "video_transcript",
    "reddit": "post_transcript",
    "facebook": "post_transcript",
    "linkedin": "transcript",
    "youku": "transcript",
}


class EveryInfraToolSpec(BaseToolSpec):
    """EveryInfra ToolSpec for structured social, e-commerce, video transcript, and search data."""

    spec_functions: List[str] = [
        "call_platform_data",
        "xiaohongshu_workflow",
        "pinduoduo_workflow",
        "extract_video_transcript",
        "web_search",
    ]

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 60.0,
        max_retries: int = 3,
    ) -> None:
        self.api_key = api_key or os.environ.get("EVERYINFRA_API_KEY", "")
        if not self.api_key:
            raise ValueError(
                "EveryInfra API key is required. Set EVERYINFRA_API_KEY or pass api_key=... "
                "(Agent key guide: https://everyinfra.com/auth.md | Free compact catalog: "
                "https://api.everyinfra.com/api/v1/social/catalog?compact=1)"
            )
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries

    def _headers(self, idempotency_key: Optional[str] = None) -> Dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "llama-index-tools-everyinfra/0.1.2",
        }
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key
        return headers

    def _request(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        poll_async: bool = True,
    ) -> Dict[str, Any]:
        idem = str(uuid.uuid4()) if method == "POST" else None
        url = f"{self.base_url}{path}"
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    resp = client.request(
                        method, url, json=payload, headers=self._headers(idem)
                    )
                    if resp.status_code in (429, 502, 503, 504) and attempt < self.max_retries - 1:
                        time.sleep(min(2**attempt, 8))
                        continue
                    resp.raise_for_status()
                    data: Dict[str, Any] = resp.json()
                    if poll_async and data.get("job_id") and data.get("status") in (
                        "submitting",
                        "running",
                        "finalizing",
                        "queued",
                    ):
                        return self._poll_job(client, str(data["job_id"]))
                    return data
            except httpx.HTTPError as exc:
                last_err = exc
                if attempt < self.max_retries - 1:
                    time.sleep(min(2**attempt, 8))
                    continue
                raise
        raise RuntimeError(f"EveryInfra request failed: {last_err}")

    def _poll_job(self, client: httpx.Client, job_id: str) -> Dict[str, Any]:
        deadline = time.monotonic() + max(self.timeout, 120.0)
        while time.monotonic() < deadline:
            resp = client.get(
                f"{self.base_url}/api/v1/jobs/{job_id}",
                headers=self._headers(),
            )
            resp.raise_for_status()
            body: Dict[str, Any] = resp.json()
            if body.get("status") not in ("submitting", "running", "finalizing", "queued"):
                return body
            time.sleep(2.0)
        return {"job_id": job_id, "status": "timeout"}

    def call_platform_data(
        self,
        platform: str,
        action: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Call any of 150+ public social, e-commerce, video, map, or company platforms (1,600+ capabilities)."""
        res = self._request(
            "POST",
            "/api/v1/social",
            {"platform": platform, "action": action, "params": params or {}},
        )
        return json.dumps(res, ensure_ascii=False)

    def xiaohongshu_workflow(
        self,
        action: str = "search",
        params: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Run Xiaohongshu sync workflows (search, comments_batch, pgy_content_square, search_users, product_search, note)."""
        return self.call_platform_data("xiaohongshu", action, params or {})

    def pinduoduo_workflow(
        self,
        action: str = "search",
        params: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Run Pinduoduo sync workflows (search, shop_products, reviews, subsidy_check, category_products, trending_searches)."""
        return self.call_platform_data("pinduoduo", action, params or {})

    def extract_video_transcript(
        self,
        platform: str,
        url: str,
    ) -> str:
        """Extract platform-native video captions ($0.56/1K) across 9 supported platforms (youtube, tiktok, douyin, bilibili, twitter, reddit, facebook, linkedin, youku)."""
        plat = platform.strip().lower()
        if plat not in TRANSCRIPT_ACTIONS:
            supported = ", ".join(sorted(TRANSCRIPT_ACTIONS))
            raise ValueError(f"Unsupported transcript platform '{platform}'. Supported: {supported}")
        return self.call_platform_data(plat, TRANSCRIPT_ACTIONS[plat], {"url": url})

    def web_search(
        self,
        query: str,
        tool: str = "web",
        num: int = 5,
    ) -> str:
        """Run live web search, page reading, sitemap mapping, or crawl across 17 EveryInfra search tools (web, deep, news, forum, scholar, crosscheck, semantic, read, map, crawl, etc.)."""
        t = tool.strip().lower()
        if t in {"read", "map", "crawl", "lens", "similar"}:
            body: Dict[str, Any] = {"tool": t, "url": query}
            if t in {"map", "crawl"}:
                body["num"] = num
        elif t == "harvest":
            body = {"tool": t, "target": query}
        else:
            body = {"tool": t, "q": query, "num": num}
        res = self._request("POST", "/api/v1/search", body)
        return json.dumps(res, ensure_ascii=False)

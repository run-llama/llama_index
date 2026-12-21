"""Parallel AI tool spec"""

from typing import Any, Dict, List, Optional, Union

import httpx

from llama_index.core.schema import Document
from llama_index.core.tools.tool_spec.base import BaseToolSpec


class ParallelWebSystemsToolSpec(BaseToolSpec):
    """
    Parallel AI tool spec

    This tool provides access to Parallel Web Systems Search and Extract
    APIs, enabling LLM agents to perform web research and content extraction.

    The Search API returns structured, compressed excerpts from web search
    results optimized for LLM consumption.

    The Extract API converts public URLs into clean, LLM-optimized markdown,
    including JavaScript-heavy pages and PDFs.
    """

    spec_functions = [
        "search",
        "extract",
    ]

    def __init__(self, api_key: str, base_url: Optional[str] = None) -> None:
        """
        Initialize with parameters

        Args:
            api_key: Your Parallel AI API key from https://platform.parallel.ai/
            base_url: Optional custom base URL for the API

        """
        self.api_key = api_key
        self.base_url = base_url or "https://api.parallel.ai"

    async def search(
        self,
        objective: Optional[str] = None,
        search_queries: Optional[List[str]] = None,
        max_results: int = 10,
        mode: Optional[str] = None,
        excerpts: Optional[Dict[str, Any]] = None,
        source_policy: Optional[Dict[str, Any]] = None,
        fetch_policy: Optional[Dict[str, Any]] = None,
    ) -> List[Document]:
        """
        Search the web and return documents with excerpts and source URLs.

        Args:
            objective: Research goal. Required if no queries are given.
            search_queries: Up to five short queries, each at most 200 characters.
            max_results: Result limit (up to 20).
            mode: fast (default), advanced for complex searches, basic for
                longer excerpts, or turbo for low latency.
            excerpts: Set max_chars_total or max_chars_per_result.
            source_policy: Domain and publication date filters.
            fetch_policy: Cache age and live fetch settings.

        """
        goal = (objective or "").strip()
        queries = [q.strip() for q in search_queries or [] if q.strip()]
        if not goal and not queries:
            raise ValueError(
                "At least one of 'objective' or 'search_queries' must be provided"
            )

        # v1 requires queries. Keep objective-only callers working within its limit.
        modes = {"one-shot": "fast", "agentic": "advanced"}
        settings: Dict[str, Any] = {"max_results": max_results}
        payload: Dict[str, Any] = {
            "search_queries": queries or [goal[:200]],
            "mode": modes.get(mode, mode) if mode else "fast",
            "advanced_settings": settings,
        }
        if goal and (queries or len(goal) > 200):
            payload["objective"] = goal
        if source_policy:
            settings["source_policy"] = source_policy
        if fetch_policy:
            settings["fetch_policy"] = fetch_policy
        per_result = None
        if isinstance(excerpts, dict):
            if "max_chars_total" in excerpts:
                payload["max_chars_total"] = excerpts["max_chars_total"]
            per_result = excerpts.get("max_chars_per_result")

        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    f"{self.base_url}/v1/search",
                    headers={"x-api-key": self.api_key},
                    json=payload,
                    timeout=60,
                )
                response.raise_for_status()
                data = response.json()

            documents = []
            for result in data.get("results", []):
                # Search v1 only enforces a total budget across results.
                text = "\n\n".join(result.get("excerpts") or [])
                if isinstance(per_result, int) and per_result >= 0:
                    text = text[:per_result]

                doc = Document(
                    text=text,
                    metadata={
                        "url": result.get("url"),
                        "title": result.get("title"),
                        "publish_date": result.get("publish_date"),
                        "search_id": data.get("search_id"),
                    },
                )
                documents.append(doc)

            return documents

        except Exception as e:
            print(f"Error calling Parallel AI Search API: {e}")
            return []

    async def extract(
        self,
        urls: List[str],
        objective: Optional[str] = None,
        search_queries: Optional[List[str]] = None,
        excerpts: Union[bool, Dict[str, Any]] = True,
        full_content: Union[bool, Dict[str, Any]] = False,
        fetch_policy: Optional[Dict[str, Any]] = None,
    ) -> List[Document]:
        """
        Extract relevant excerpts or full Markdown from web pages and PDFs.

        Args:
            urls: Up to 20 public URLs.
            objective: Research goal to focus the excerpts.
            search_queries: Keywords to focus the excerpts.
            excerpts: Include excerpts or set max_chars_total and
                max_chars_per_result. Use False with full_content=True
                to omit excerpts from document metadata.
            full_content: Return page text instead of excerpts. Pass a dict
                with max_chars_per_result to limit each page.
            fetch_policy: Cache age and live fetch settings.

        """
        settings: Dict[str, Any] = {"full_content": full_content}
        payload: Dict[str, Any] = {"urls": urls, "advanced_settings": settings}
        if objective:
            payload["objective"] = objective
        if search_queries:
            payload["search_queries"] = search_queries
        if fetch_policy:
            settings["fetch_policy"] = fetch_policy
        if isinstance(excerpts, dict):
            if "max_chars_total" in excerpts:
                payload["max_chars_total"] = excerpts["max_chars_total"]
            if "max_chars_per_result" in excerpts:
                settings["excerpt_settings"] = {
                    "max_chars_per_result": excerpts["max_chars_per_result"]
                }

        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    f"{self.base_url}/v1/extract",
                    headers={"x-api-key": self.api_key},
                    json=payload,
                    timeout=60,
                )
                response.raise_for_status()
                data = response.json()

            documents = []
            for result in data.get("results", []):
                # v1 always returns excerpts, even for full-page requests.
                excerpts_list = (
                    result.get("excerpts", []) if excerpts is not False else []
                )
                text = result.get("full_content") or "\n\n".join(excerpts_list)

                doc = Document(
                    text=text,
                    metadata={
                        "url": result.get("url"),
                        "title": result.get("title"),
                        "publish_date": result.get("publish_date"),
                        "extract_id": data.get("extract_id"),
                        "excerpts": excerpts_list,
                    },
                )
                documents.append(doc)

            # handle any errors in response
            for error in data.get("errors", []):
                message = error.get("content") or error.get(
                    "error_type", "Unknown error"
                )
                doc = Document(
                    text=f"Error extracting content: {message}",
                    metadata={
                        "url": error.get("url"),
                        "error_type": error.get("error_type"),
                        "http_status_code": error.get("http_status_code"),
                        "extract_id": data.get("extract_id"),
                    },
                )
                documents.append(doc)

            return documents

        except Exception as e:
            print(f"Error calling Parallel AI Extract API: {e}")
            return []

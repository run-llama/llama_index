"""Context.dev tool spec for LlamaIndex."""

import os
from typing import Any, ClassVar

import httpx
from llama_index.core.schema import Document
from llama_index.core.tools.tool_spec.base import BaseToolSpec


class ContextToolSpec(BaseToolSpec):
    """Context.dev web search and page scraping tool spec."""

    spec_functions: ClassVar[list[str]] = ["search", "scrape"]

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = "https://api.context.dev",
        timeout: float = 30.0,
    ) -> None:
        """Initialize with Context.dev API key and optional base URL."""
        self.api_key = (api_key or os.environ.get("CONTEXT_API_KEY", "")).strip()
        if not self.api_key:
            raise ValueError(
                "Context API key is required. Pass api_key or set CONTEXT_API_KEY."
            )
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _headers(self) -> dict[str, str]:
        return {
            "X-API-Key": self.api_key,
            "Content-Type": "application/json",
        }

    def search(
        self,
        query: str,
        num_results: int = 5,
        search_type: str | None = None,
        include_domains: list[str] | None = None,
        exclude_domains: list[str] | None = None,
    ) -> list[Document]:
        """Search the web using Context.dev and return Document results."""
        payload: dict[str, Any] = {
            "query": query,
            "numResults": num_results,
        }
        if search_type:
            payload["type"] = search_type
        if include_domains:
            payload["includeDomains"] = include_domains
        if exclude_domains:
            payload["excludeDomains"] = exclude_domains

        response = httpx.post(
            f"{self.base_url}/v1/search",
            headers=self._headers(),
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()

        documents: list[Document] = []
        for item in data.get("results", []):
            url = item.get("url", "")
            title = item.get("title", "")
            highlights = item.get("highlights")
            highlight_text = (
                "\n".join(str(h) for h in highlights)
                if isinstance(highlights, list)
                else ""
            )
            text = (
                item.get("text")
                or item.get("snippet")
                or highlight_text
                or title
                or url
            )
            metadata: dict[str, Any] = {"title": title, "url": url}
            if item.get("publishedDate"):
                metadata["published_date"] = item["publishedDate"]
            documents.append(Document(text=str(text), metadata=metadata))
        return documents

    def scrape(
        self,
        url: str,
        format: str = "markdown",
    ) -> list[Document]:
        """Scrape a web page using Context.dev and return its content as a Document."""
        response = httpx.post(
            f"{self.base_url}/v1/web/scrape",
            headers=self._headers(),
            json={"url": url, "format": format},
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()

        content = (
            data.get("markdown")
            or data.get("content")
            or data.get("text")
            or ""
        )
        metadata: dict[str, Any] = {"url": data.get("url") or url}
        if data.get("title"):
            metadata["title"] = data["title"]
        return [Document(text=str(content), metadata=metadata)]

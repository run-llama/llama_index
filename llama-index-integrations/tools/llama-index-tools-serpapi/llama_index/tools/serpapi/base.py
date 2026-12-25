"""SerpApi search tool spec."""

import os
from contextlib import closing
from itertools import islice
from typing import Any, ClassVar

import httpx
from llama_index.core.schema import Document
from llama_index.core.tools.tool_spec.base import BaseToolSpec


class SerpApiToolSpec(BaseToolSpec):
    """Search the web with SerpApi."""

    spec_functions: ClassVar[list[str]] = ["search"]

    def __init__(
        self,
        api_key: str | None = None,
        engine: str = "google",
        base_url: str = "https://serpapi.com/search",
        timeout: float = 30.0,
        proxy: str | None = None,
    ) -> None:
        """
        Initialize with an API key or the SERPAPI_API_KEY environment variable.

        Pass a proxy URL to route search requests through a proxy.
        """
        self._api_key = api_key or os.environ.get("SERPAPI_API_KEY")
        if not self._api_key:
            raise ValueError("Pass an API key or set SERPAPI_API_KEY.")
        self.engine = engine
        self.base_url = base_url
        self.timeout = timeout
        self.proxy = httpx.Proxy(proxy) if proxy is not None else None

    def search(
        self,
        query: str,
        engine: str | None = None,
        num_results: int = 5,
        **extra_params: Any,
    ) -> list[Document]:
        """
        Search the web and return organic results as documents.

        Args:
            query: The search query.
            engine: Override the configured SerpApi engine for this search.
            num_results: Maximum number of documents to return.
            **extra_params: Additional SerpApi search parameters, such as hl or gl.

        """
        if num_results <= 0:
            return []

        engine = self.engine if engine is None else engine
        extra_params.pop("api_key", None)
        extra_params.update(q=query, engine=engine, source="llama-index")
        data = self._request(extra_params)
        error = data.get("error")
        if error and (
            not isinstance(error, str) or "hasn't returned any results" not in error
        ):
            # The error body can contain credentials echoed by the server.
            del data, error
            raise RuntimeError("SerpApi reported a search error.")

        return [
            Document(
                text=result.get("snippet") or result.get("title") or "",
                metadata={
                    "url": result.get("link"),
                    "title": result.get("title"),
                    "position": result.get("position"),
                    "engine": engine,
                },
            )
            for result in islice(data.get("organic_results") or (), num_results)
        ]

    def _request(self, params: dict[str, Any]) -> dict[str, Any]:
        try:
            # HTTPX Client logs the full URL, including the query-string API key.
            with (
                httpx.HTTPTransport(proxy=self.proxy) as transport,
                closing(
                    transport.handle_request(
                        httpx.Request(
                            "GET",
                            self.base_url,
                            params={**params, "api_key": self._api_key},
                            headers={"Accept": "application/json"},
                            extensions={
                                "timeout": httpx.Timeout(self.timeout).as_dict()
                            },
                        )
                    )
                ) as response,
            ):
                if not response.is_success:
                    raise RuntimeError(
                        f"SerpApi request failed (HTTP {response.status_code})."
                    )
                response.read()
        except (httpx.HTTPError, httpx.InvalidURL):
            pass
        else:
            try:
                data = response.json()
            except ValueError:
                pass
            else:
                if isinstance(data, dict):
                    return data
                del data
            raise RuntimeError("SerpApi returned an invalid JSON response.")

        raise RuntimeError("SerpApi request failed.")

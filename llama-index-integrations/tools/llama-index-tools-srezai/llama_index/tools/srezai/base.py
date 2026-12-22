"""LlamaIndex tool spec for srezAI web access."""

from __future__ import annotations

import json
from typing import Any, List, Optional

from llama_index.core.tools.tool_spec.base import BaseToolSpec


class SrezAIToolSpec(BaseToolSpec):
    """Web access for agents: search, page reading, extraction, answer search."""

    spec_functions = [
        "search",
        "read_url",
        "read_urls",
        "extract",
        "answer_search",
        "transcript",
    ]

    def __init__(self, api_key: Optional[str] = None, base_url: str = "https://srezai.ru") -> None:
        from srezai import SrezAI

        kwargs: dict[str, Any] = {"base_url": base_url}
        if api_key:
            kwargs["api_key"] = api_key
        self._client = SrezAI(**kwargs)

    @staticmethod
    def _dump(data: Any) -> str:
        return json.dumps(data, ensure_ascii=False)

    def search(self, query: str, num: int = 5, time_range: str = "all") -> str:
        """Search the web and return results as JSON.

        Args:
            query (str): Search query in natural language.
            num (int): Number of results, 1-10.
            time_range (str): Freshness filter: day, week, month, year or all.
        """
        return self._dump(self._client.search(query, num=num, time_range=time_range))

    def read_url(self, url: str, max_chars: int = 8000) -> str:
        """Open a page and return its text as clean Markdown. Handles PDF and Office files.

        Args:
            url (str): Page URL.
            max_chars (int): How many characters to return.
        """
        return self._dump(self._client.read_url(url, max_chars=max_chars))

    def read_urls(self, urls: List[str], max_chars: int = 4000) -> str:
        """Read several pages in one call (up to 10).

        Args:
            urls (List[str]): Page URLs.
            max_chars (int): Characters per page.
        """
        return self._dump(self._client.read_urls(list(urls), max_chars=max_chars))

    def extract(self, fields: dict, url: str, instruction: Optional[str] = None) -> str:
        """Extract 2-5 fields from a page by a short schema and return JSON.

        Args:
            fields (dict): Field schema, e.g. {"title": "string", "price": "number?"}.
            url (str): Page URL.
            instruction (str): Optional hint about which values to take.
        """
        kwargs: dict[str, Any] = {"instruction": instruction} if instruction else {}
        return self._dump(self._client.extract(fields, url=url, **kwargs))

    def answer_search(self, query: str, depth: str = "balanced") -> str:
        """Answer a question with sources and per-source relevance.

        Args:
            query (str): Question in natural language.
            depth (str): fast, balanced or deep.
        """
        return self._dump(self._client.answer_search(query, depth=depth))

    def transcript(self, url: str) -> str:
        """Get a video transcript with timecodes.

        Args:
            url (str): Video URL.
        """
        return self._dump(self._client.transcript(url))

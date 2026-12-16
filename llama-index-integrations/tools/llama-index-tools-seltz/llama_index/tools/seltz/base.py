"""Seltz tool spec."""

from typing import List, Optional

from llama_index.core.schema import Document
from llama_index.core.tools.tool_spec.base import BaseToolSpec
from seltz import FetchStatus, Seltz


class SeltzToolSpec(BaseToolSpec):
    """
    Seltz web knowledge tool spec.

    Seltz provides fast, up-to-date web data with context-engineered
    web content and sources for real-time AI reasoning.
    """

    spec_functions = ["search", "fetch", "answer"]

    def __init__(self, api_key: str) -> None:
        """
        Initialize with parameters.

        Args:
            api_key: Seltz API key. Obtain one in the Seltz Console:
                https://console.seltz.ai?utm_source=llamaindex&utm_medium=integration&utm_campaign=marketplace

        """
        self.client = Seltz(api_key=api_key)

    def search(
        self,
        query: str,
        max_documents: Optional[int] = 10,
    ) -> List[Document]:
        """
        Search the web using Seltz and return relevant documents with sources.

        Args:
            query: The search query text.
            max_documents: Maximum number of documents to return (default: 10).

        Returns:
            A list of Document objects containing web content and source URLs.

        """
        response = self.client.search(query, max_results=max_documents)
        return [
            Document(text=doc.content or "", metadata={"url": doc.url or ""})
            for doc in response.documents
        ]

    def fetch(self, urls: List[str]) -> List[Document]:
        """
        Fetch the full content of web pages as Markdown.

        Use this to read a page in full, for example a URL returned by search.
        Pages that cannot be fetched are left out of the results.

        Args:
            urls: The URLs to fetch, at most 20. Each must be an absolute
                http or https URL.

        Returns:
            A list of Document objects with the page content as Markdown and
            the page URL in the metadata.

        """
        response = self.client.fetch(urls)
        return [
            Document(text=result.markdown, metadata={"url": result.requested_url})
            for result in response.results
            if result.status == FetchStatus.FETCH_STATUS_OK
        ]

    def answer(self, query: str) -> str:
        """
        Answer a question in natural language, grounded in web search results.

        Use this when a direct answer is needed rather than a list of documents.
        The answer ends with the URLs of the sources it cites.

        Args:
            query: The question to answer.

        Returns:
            The answer as Markdown, followed by its source URLs.

        """
        response = self.client.answer(query)
        urls = [citation.url for citation in response.citations if citation.url]
        if not urls:
            return response.answer
        sources = "\n".join(f"- {url}" for url in urls)
        return f"{response.answer}\n\nSources:\n{sources}"

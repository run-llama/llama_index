"""Tests for Parallel AI tool spec."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from llama_index.core.schema import Document
from llama_index.tools.parallel_web_systems import ParallelWebSystemsToolSpec


class TestParallelWebSystemsToolSpec:
    """Test suite for ParallelWebSystemsToolSpec."""

    def test_initialization(self) -> None:
        """Test that the tool spec initializes correctly."""
        api_key = "test-api-key"
        tool = ParallelWebSystemsToolSpec(api_key=api_key)

        assert tool.api_key == api_key
        assert tool.base_url == "https://api.parallel.ai"

    def test_initialization_with_custom_base_url(self) -> None:
        """Test initialization with a custom base URL."""
        api_key = "test-api-key"
        custom_url = "https://custom.api.com"
        tool = ParallelWebSystemsToolSpec(api_key=api_key, base_url=custom_url)

        assert tool.api_key == api_key
        assert tool.base_url == custom_url

    @pytest.mark.asyncio
    async def test_search_requires_objective_or_queries(self) -> None:
        """Test that search raises error when neither objective nor search_queries provided."""
        tool = ParallelWebSystemsToolSpec(api_key="test-key")

        with pytest.raises(ValueError) as exc_info:
            await tool.search()

        assert (
            "At least one of 'objective' or 'search_queries' must be provided"
            in str(exc_info.value)
        )

    @patch("llama_index.tools.parallel_web_systems.base.httpx.AsyncClient")
    @pytest.mark.asyncio
    async def test_search_with_objective(self, mock_async_client: MagicMock) -> None:
        """Test successful search operation with objective."""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "search_id": "search_123",
            "results": [
                {
                    "url": "https://example.com/1",
                    "title": "Test Title 1",
                    "publish_date": "2024-01-15",
                    "excerpts": ["Sample excerpt 1", "Sample excerpt 2"],
                },
                {
                    "url": "https://example.com/2",
                    "title": "Test Title 2",
                    "publish_date": "2024-01-16",
                    "excerpts": ["Another excerpt"],
                },
            ],
        }
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        mock_async_client.return_value.__aenter__.return_value = mock_client

        tool = ParallelWebSystemsToolSpec(api_key="test-key")
        results = await tool.search(
            objective="What was the GDP of France in 2023?", max_results=5
        )

        call = mock_client.post.call_args
        assert call.args[0] == "https://api.parallel.ai/v1/search"
        assert call.kwargs["headers"] == {"x-api-key": "test-key"}
        assert call.kwargs["json"] == {
            "mode": "fast",
            "search_queries": ["What was the GDP of France in 2023?"],
            "advanced_settings": {"max_results": 5},
        }

        # Assertions
        assert len(results) == 2
        assert all(isinstance(doc, Document) for doc in results)
        assert "Sample excerpt 1" in results[0].text
        assert "Sample excerpt 2" in results[0].text
        assert results[0].metadata["url"] == "https://example.com/1"
        assert results[0].metadata["title"] == "Test Title 1"
        assert results[0].metadata["search_id"] == "search_123"

    @patch("llama_index.tools.parallel_web_systems.base.httpx.AsyncClient")
    @pytest.mark.asyncio
    async def test_search_with_queries(self, mock_async_client: MagicMock) -> None:
        """Test search with search_queries."""
        mock_response = MagicMock()
        mock_response.json.return_value = {"search_id": "search_456", "results": []}
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        mock_async_client.return_value.__aenter__.return_value = mock_client

        tool = ParallelWebSystemsToolSpec(api_key="test-key")
        await tool.search(
            search_queries=["renewable energy 2024", "solar power"],
            max_results=10,
            mode="agentic",
        )
        assert mock_client.post.call_args.kwargs["json"]["mode"] == "advanced"

    @patch("llama_index.tools.parallel_web_systems.base.httpx.AsyncClient")
    @pytest.mark.asyncio
    async def test_search_api_error(
        self, mock_async_client: MagicMock, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Test search handles API errors gracefully."""
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=Exception("API Error"))
        mock_async_client.return_value.__aenter__.return_value = mock_client

        tool = ParallelWebSystemsToolSpec(api_key="test-key")
        results = await tool.search(objective="test query")

        assert results == []

        captured = capsys.readouterr()
        assert "Error calling Parallel AI Search API" in captured.out

    @patch("llama_index.tools.parallel_web_systems.base.httpx.AsyncClient")
    @pytest.mark.asyncio
    async def test_extract_success(self, mock_async_client: MagicMock) -> None:
        """Test successful extract operation."""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "extract_id": "extract_123",
            "results": [
                {
                    "url": "https://en.wikipedia.org/wiki/AI",
                    "title": "Artificial intelligence - Wikipedia",
                    "publish_date": "2024-01-15",
                    "excerpts": ["AI excerpt 1", "AI excerpt 2"],
                    "full_content": None,
                },
            ],
            "errors": [],
        }
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        mock_async_client.return_value.__aenter__.return_value = mock_client

        tool = ParallelWebSystemsToolSpec(api_key="test-key")
        results = await tool.extract(
            urls=["https://en.wikipedia.org/wiki/AI"],
            objective="What are the main applications of AI?",
            search_queries=["AI applications"],
            excerpts={"max_chars_total": 7000, "max_chars_per_result": 2000},
            fetch_policy={"max_age_seconds": 3600},
        )

        assert mock_client.post.call_args.kwargs["json"] == {
            "urls": ["https://en.wikipedia.org/wiki/AI"],
            "objective": "What are the main applications of AI?",
            "search_queries": ["AI applications"],
            "max_chars_total": 7000,
            "advanced_settings": {
                "full_content": False,
                "fetch_policy": {"max_age_seconds": 3600},
                "excerpt_settings": {"max_chars_per_result": 2000},
            },
        }

        assert len(results) == 1
        assert isinstance(results[0], Document)
        assert "AI excerpt 1" in results[0].text
        assert results[0].metadata["url"] == "https://en.wikipedia.org/wiki/AI"
        assert results[0].metadata["extract_id"] == "extract_123"

    @patch("llama_index.tools.parallel_web_systems.base.httpx.AsyncClient")
    @pytest.mark.asyncio
    async def test_extract_with_full_content(
        self, mock_async_client: MagicMock
    ) -> None:
        """Test extract with full content enabled."""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "extract_id": "extract_456",
            "results": [
                {
                    "url": "https://example.com/article",
                    "title": "Test Article",
                    "full_content": "# Full Article Content\n\nThis is the full content...",
                    "excerpts": ["v1 returns these even for full pages"],
                },
            ],
            "errors": [],
        }
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        mock_async_client.return_value.__aenter__.return_value = mock_client

        tool = ParallelWebSystemsToolSpec(api_key="test-key")
        results = await tool.extract(
            urls=["https://example.com/article"],
            full_content=True,
            excerpts=False,
        )

        assert len(results) == 1
        assert "Full Article Content" in results[0].text
        assert results[0].metadata["excerpts"] == []
        call = mock_client.post.call_args
        assert call.args[0] == "https://api.parallel.ai/v1/extract"
        assert call.kwargs["json"] == {
            "urls": ["https://example.com/article"],
            "advanced_settings": {"full_content": True},
        }

    @patch("llama_index.tools.parallel_web_systems.base.httpx.AsyncClient")
    @pytest.mark.asyncio
    async def test_extract_handles_errors(self, mock_async_client: MagicMock) -> None:
        """Test extract handles URL errors gracefully"""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "extract_id": "extract_789",
            "results": [],
            "errors": [
                {
                    "url": "https://invalid-url.com/",
                    "error_type": "fetch_failed",
                    "content": "Failed to fetch URL",
                },
                {
                    "url": "https://httpbin.org/status/404",
                    "error_type": "http_error",
                    "http_status_code": 404,
                    "content": None,
                },
            ],
        }
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        mock_async_client.return_value.__aenter__.return_value = mock_client

        tool = ParallelWebSystemsToolSpec(api_key="test-key")
        results = await tool.extract(
            urls=["https://invalid-url.com/", "https://httpbin.org/status/404"]
        )

        assert results[0].text == "Error extracting content: Failed to fetch URL"
        assert results[0].metadata["error_type"] == "fetch_failed"
        assert results[1].text == "Error extracting content: http_error"
        assert results[1].metadata["http_status_code"] == 404

    @patch("llama_index.tools.parallel_web_systems.base.httpx.AsyncClient")
    @pytest.mark.asyncio
    async def test_extract_api_error(
        self, mock_async_client: MagicMock, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Test extract handles API errors gracefully."""
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=Exception("Network Error"))
        mock_async_client.return_value.__aenter__.return_value = mock_client

        tool = ParallelWebSystemsToolSpec(api_key="test-key")
        results = await tool.extract(urls=["https://example.com"])

        assert results == []
        captured = capsys.readouterr()
        assert "Error calling Parallel AI Extract API" in captured.out

    def test_agent_tools(self) -> None:
        tools = ParallelWebSystemsToolSpec(api_key="test-key").to_tool_list()
        schemas = [tool.metadata.to_openai_tool() for tool in tools]
        assert [schema["function"]["name"] for schema in schemas] == [
            "search",
            "extract",
        ]

    @pytest.mark.asyncio
    async def test_search_excerpt_limits(self) -> None:
        tool = ParallelWebSystemsToolSpec(api_key="test-key")
        limits = {"max_chars_total": 7000, "max_chars_per_result": 7}
        with patch("httpx.AsyncClient.post") as post:
            post.return_value = MagicMock()
            post.return_value.json.return_value = {
                "results": [{"excerpts": ["one", "two"]}, {"excerpts": ["short"]}]
            }
            docs = await tool.search(
                objective="Find the delimiters for inline metadata.",
                search_queries=["PEP 723 metadata"],
                excerpts=limits,
                source_policy={"include_domains": ["peps.python.org"]},
                fetch_policy={"max_age_seconds": 3600},
                mode="one-shot",
            )

        assert [doc.text for doc in docs] == ["one\n\ntw", "short"]
        assert post.call_args.kwargs["json"] == {
            "objective": "Find the delimiters for inline metadata.",
            "search_queries": ["PEP 723 metadata"],
            "mode": "fast",
            "max_chars_total": 7000,
            "advanced_settings": {
                "max_results": 10,
                "source_policy": {"include_domains": ["peps.python.org"]},
                "fetch_policy": {"max_age_seconds": 3600},
            },
        }

    @pytest.mark.asyncio
    async def test_long_objective_preserved(self) -> None:
        tool = ParallelWebSystemsToolSpec(api_key="test-key")
        goal = "Long objective " * 15 + "with a final constraint."
        with patch("httpx.AsyncClient.post") as post:
            post.return_value = MagicMock()
            post.return_value.json.return_value = {"results": []}
            await tool.search(objective=goal, search_queries=[" "])

        payload = post.call_args.kwargs["json"]
        assert payload["search_queries"] == [goal[:200]]
        assert payload["objective"] == goal

"""OpenAI-Like embeddings."""

from typing import Any, Dict, List, Optional

import httpx
from llama_index.core.bridge.pydantic import Field
from llama_index.core.callbacks.base import CallbackManager
from llama_index.embeddings.openai import OpenAIEmbedding


class OpenAILikeEmbedding(OpenAIEmbedding):
    """
    OpenAI-Like class for embeddings.

    Args:
        model_name (str):
            Model for embedding.
        api_key (str):
            The API key (if any) to use for the embedding API.
        api_base (str):
            The base URL for the embedding API.
        api_version (str):
            The version for the embedding API.
        max_retries (int):
            The maximum number of retries for the embedding API.
        timeout (float):
            The timeout for the embedding API.
        reuse_client (bool):
            Whether to reuse the client for the embedding API.
        callback_manager (CallbackManager):
            The callback manager for the embedding API.
        default_headers (Dict[str, str]):
            The default headers for the embedding API.
        additional_kwargs (Dict[str, Any]):
            Additional kwargs for the embedding API.
        dimensions (int):
            The number of dimensions for the embedding API.
        query_instruction (Optional[str]):
            Instruction prepended to query text without changing its newlines.
        text_instruction (Optional[str]):
            Instruction prepended to text without changing its newlines.

    Example:
        ```bash
        pip install llama-index-embeddings-openai-like
        ```

        ```python
        from llama_index.embeddings.openai_like import OpenAILikeEmbedding

        embedding = OpenAILikeEmbedding(
            model_name="my-model-name",
            api_base="http://localhost:1234/v1",
            api_key="fake",
            embed_batch_size=10,
        )
        ```

    """

    query_instruction: Optional[str] = Field(
        default=None, description="Instruction to prepend to query text."
    )
    text_instruction: Optional[str] = Field(
        default=None, description="Instruction to prepend to text."
    )

    def __init__(
        self,
        model_name: str,
        embed_batch_size: int = 10,
        dimensions: Optional[int] = None,
        additional_kwargs: Optional[Dict[str, Any]] = None,
        api_key: str = "fake",
        api_base: Optional[str] = None,
        api_version: Optional[str] = None,
        max_retries: int = 10,
        timeout: float = 60.0,
        reuse_client: bool = True,
        callback_manager: Optional[CallbackManager] = None,
        default_headers: Optional[Dict[str, str]] = None,
        http_client: Optional[httpx.Client] = None,
        async_http_client: Optional[httpx.AsyncClient] = None,
        num_workers: Optional[int] = None,
        query_instruction: Optional[str] = None,
        text_instruction: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        # ensure model is not passed in kwargs, will cause error in parent class
        if "model" in kwargs:
            raise ValueError(
                "Use `model_name` instead of `model` to initialize OpenAILikeEmbedding"
            )

        super().__init__(
            model_name=model_name,
            embed_batch_size=embed_batch_size,
            dimensions=dimensions,
            query_instruction=query_instruction,
            text_instruction=text_instruction,
            callback_manager=callback_manager,
            additional_kwargs=additional_kwargs,
            api_key=api_key,
            api_base=api_base,
            api_version=api_version,
            max_retries=max_retries,
            reuse_client=reuse_client,
            timeout=timeout,
            default_headers=default_headers,
            http_client=http_client,
            async_http_client=async_http_client,
            num_workers=num_workers,
            **kwargs,
        )

    def _get_query_embedding(self, query: str) -> List[float]:
        """Get a query embedding, preserving newlines in an instruction."""
        if not self.query_instruction:
            return super()._get_query_embedding(query)

        client = self._get_client()
        retry_decorator = self._create_retry_decorator()
        instructed_query = self.query_instruction + query.replace("\n", " ")

        @retry_decorator
        def _retryable_get_embedding() -> List[float]:
            response = client.embeddings.create(
                input=[instructed_query],
                model=self._query_engine,
                **self.additional_kwargs,
            )
            return response.data[0].embedding

        return _retryable_get_embedding()

    async def _aget_query_embedding(self, query: str) -> List[float]:
        """Asynchronously get a query embedding with its instruction."""
        if not self.query_instruction:
            return await super()._aget_query_embedding(query)

        aclient = self._get_aclient()
        retry_decorator = self._create_retry_decorator()
        instructed_query = self.query_instruction + query.replace("\n", " ")

        @retry_decorator
        async def _retryable_aget_embedding() -> List[float]:
            response = await aclient.embeddings.create(
                input=[instructed_query],
                model=self._query_engine,
                **self.additional_kwargs,
            )
            return response.data[0].embedding

        return await _retryable_aget_embedding()

    def _get_text_embedding(self, text: str) -> List[float]:
        """Get a text embedding, preserving newlines in an instruction."""
        if not self.text_instruction:
            return super()._get_text_embedding(text)

        client = self._get_client()
        retry_decorator = self._create_retry_decorator()
        instructed_text = self.text_instruction + text.replace("\n", " ")

        @retry_decorator
        def _retryable_get_embedding() -> List[float]:
            response = client.embeddings.create(
                input=[instructed_text],
                model=self._text_engine,
                **self.additional_kwargs,
            )
            return response.data[0].embedding

        return _retryable_get_embedding()

    async def _aget_text_embedding(self, text: str) -> List[float]:
        """Asynchronously get a text embedding with its instruction."""
        if not self.text_instruction:
            return await super()._aget_text_embedding(text)

        aclient = self._get_aclient()
        retry_decorator = self._create_retry_decorator()
        instructed_text = self.text_instruction + text.replace("\n", " ")

        @retry_decorator
        async def _retryable_aget_embedding() -> List[float]:
            response = await aclient.embeddings.create(
                input=[instructed_text],
                model=self._text_engine,
                **self.additional_kwargs,
            )
            return response.data[0].embedding

        return await _retryable_aget_embedding()

    def _get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Get batch text embeddings with the configured instruction."""
        if not self.text_instruction:
            return super()._get_text_embeddings(texts)

        assert len(texts) <= 2048, "The batch size should not be larger than 2048."
        client = self._get_client()
        retry_decorator = self._create_retry_decorator()
        instructed_texts = [
            self.text_instruction + text.replace("\n", " ") for text in texts
        ]

        @retry_decorator
        def _retryable_get_embeddings() -> List[List[float]]:
            response = client.embeddings.create(
                input=instructed_texts,
                model=self._text_engine,
                **self.additional_kwargs,
            )
            return [item.embedding for item in response.data]

        return _retryable_get_embeddings()

    async def _aget_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Asynchronously get batch text embeddings with the instruction."""
        if not self.text_instruction:
            return await super()._aget_text_embeddings(texts)

        assert len(texts) <= 2048, "The batch size should not be larger than 2048."
        aclient = self._get_aclient()
        retry_decorator = self._create_retry_decorator()
        instructed_texts = [
            self.text_instruction + text.replace("\n", " ") for text in texts
        ]

        @retry_decorator
        async def _retryable_aget_embeddings() -> List[List[float]]:
            response = await aclient.embeddings.create(
                input=instructed_texts,
                model=self._text_engine,
                **self.additional_kwargs,
            )
            return [item.embedding for item in response.data]

        return await _retryable_aget_embeddings()

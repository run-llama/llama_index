# OpenAILike Embeddings

This integration allows you to use OpenAI-like embeddings APIs with LlamaIndex.

## Installation

```bash
pip install llama-index-embeddings-openai-like
```

## Usage

```python
from llama_index.embeddings.openai_like import OpenAILikeEmbedding

embedding = OpenAILikeEmbedding(
    model_name="my-model-name",
    api_key="fake",
    api_base="http://localhost:1234/v1",
    embed_batch_size=10,
)
```

## Using Instructions for Better Retrieval

Some embedding models, such as EmbeddingGemma, Qwen3-Embedding, e5, and
nomic-embed-text, expect task instructions to be prepended to queries and
documents. OpenAI-compatible servers such as llama.cpp and Ollama's `/v1`
endpoint do not add those instructions themselves.

`query_instruction` and `text_instruction` default to `None`. When set, each
value is prepended as given, including any trailing spaces or newlines.

```python
embedding = OpenAILikeEmbedding(
    model_name="Qwen/Qwen3-Embedding-0.6B",
    api_key="fake",
    api_base="http://localhost:8080/v1",
    query_instruction=(
        "Instruct: Given a web search query, retrieve relevant passages that "
        "answer the query\nQuery: "
    ),
)

query_embedding = embedding.get_query_embedding("What is machine learning?")
text_embedding = embedding.get_text_embedding(
    "Machine learning is a method of data analysis."
)
```

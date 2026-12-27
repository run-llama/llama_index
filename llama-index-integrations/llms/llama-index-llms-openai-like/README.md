# LlamaIndex Llms Integration: Openai Like

`pip install llama-index-llms-openai-like`

This package is a thin wrapper around the OpenAI API. It is designed to be used with the OpenAI API, but can be used with any OpenAI-compatible API.

## Usage

```python
from llama_index.llms.openai_like import OpenAILike

llm = OpenAILike(
    model="model-name",
    api_base="http://localhost:1234/v1",
    api_key="fake",
    # Explicitly set the context window to match the model's context window
    context_window=128000,
    # Controls whether the model uses chat or completion endpoint
    is_chat_model=True,
    # Controls whether the model supports function calling
    is_function_calling_model=False,
)
```

## Stream a chat response from a hosted endpoint

The [GreenPT quickstart](https://docs.greenpt.ai/get-started) uses the EU base URL below. Set `GREENPT_API_KEY` in your environment. Use the base URL ending in `/v1` because the client appends `/chat/completions`.

```python
import os

from llama_index.llms.openai_like import OpenAILike

llm = OpenAILike(
    model="glm-5.3",
    api_base="https://api.greenpt.ai/v1",
    api_key=os.environ["GREENPT_API_KEY"],
    is_chat_model=True,
)
for chunk in llm.stream_complete("Name the capital of France."):
    print(chunk.delta or "", end="", flush=True)
```

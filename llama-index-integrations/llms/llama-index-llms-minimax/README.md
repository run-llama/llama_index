# LlamaIndex Llms Integration: MiniMax

This is the MiniMax integration for LlamaIndex. Visit [MiniMax](https://platform.minimax.io/docs/api-reference/text-openai-api) for information on how to get an API key and which models are supported.

## Installation

```bash
pip install llama-index-llms-minimax
```

## Usage

```python
from llama_index.llms.minimax import MiniMax

llm = MiniMax(model="MiniMax-M2.7", api_key="your-api-key")

response = llm.complete("Explain the importance of low latency LLMs")
print(response)
```

### Available Models

| Model                    | Description                                                    |
| ------------------------ | -------------------------------------------------------------- |
| `MiniMax-M4`             | Multimodal reasoning with tool calling, image and video inputs |
| `MiniMax-M2.7`           | Reasoning and coding (default)                                 |
| `MiniMax-M2.7-highspeed` | High-speed version of M2.7 for low-latency scenarios           |
| `MiniMax-M2.5`           | Peak Performance. Ultimate Value. Master the Complex.          |
| `MiniMax-M2.5-highspeed` | Same performance, faster and more agile.                       |

M4 has a 1,000,000-token context window and a maximum output of 262,144 tokens.
The M2.7 and M2.5 models above support a 204,800-token context window.

Use `reasoning_effort` to select `low`, `medium`, `high`, `xhigh`, or `max` on
M4. Omitting it uses the provider default of `max`. Set `max_tokens` to limit
the total output, including reasoning.

```python
llm = MiniMax(model="MiniMax-M4", reasoning_effort="high", max_tokens=4096)
```

When continuing a tool call, pass the original `response.message` in the chat
history so the adapter can send its thinking blocks and tool-call IDs.

### Environment Variables

You can set the `MINIMAX_API_KEY` environment variable instead of passing `api_key` directly:

```bash
export MINIMAX_API_KEY="your-api-key"
```

```python
from llama_index.llms.minimax import MiniMax

llm = MiniMax(model="MiniMax-M2.7")
```

### Custom Base URL

For users in mainland China, use the domestic API endpoint:

```python
llm = MiniMax(
    model="MiniMax-M2.7",
    api_base="https://api.minimax.cn/v1",
)
```

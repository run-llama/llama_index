from unittest.mock import MagicMock

from llama_index.core.llms import ChatMessage
from llama_index.llms.ollama import Ollama


def ollama(**kwargs) -> Ollama:
    return Ollama(model="qwen3:8b", **kwargs)


def test_a_per_call_think_false_is_sent_when_the_model_has_no_default() -> None:
    llm = ollama()
    client = MagicMock()
    client.chat.return_value = {"message": {"role": "assistant", "content": "ok"}}
    llm._client = client

    llm.chat([ChatMessage(role="user", content="hi")], think=False)

    assert client.chat.call_args.kwargs["think"] is False


def test_a_per_call_think_false_overrides_thinking_true_on_the_model() -> None:
    llm = ollama(thinking=True)
    client = MagicMock()
    client.chat.return_value = {"message": {"role": "assistant", "content": "ok"}}
    llm._client = client

    llm.chat([ChatMessage(role="user", content="hi")], think=False)

    assert client.chat.call_args.kwargs["think"] is False


def test_the_model_default_still_applies_without_a_per_call_value() -> None:
    llm = ollama(thinking=True)
    client = MagicMock()
    client.chat.return_value = {"message": {"role": "assistant", "content": "ok"}}
    llm._client = client

    llm.chat([ChatMessage(role="user", content="hi")])

    assert client.chat.call_args.kwargs["think"] is True

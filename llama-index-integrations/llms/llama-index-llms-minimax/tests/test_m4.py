from base64 import b64encode
from io import BytesIO

import pytest
from llama_index.core.base.llms.types import (
    ChatMessage,
    ImageBlock,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
    VideoBlock,
)
from llama_index.llms.minimax import MiniMax


def test_m4_metadata_and_overrides() -> None:
    llm = MiniMax(model="MiniMax-M4", api_key="test-key")
    assert llm.metadata.context_window == 1_000_000
    assert llm.metadata.is_function_calling_model
    custom = MiniMax(
        model=llm.model,
        api_key="test-key",
        context_window=8192,
        is_function_calling_model=False,
    )
    assert custom.metadata.context_window == 8192
    assert not custom.metadata.is_function_calling_model


@pytest.mark.parametrize("effort", [None, "low", "medium", "high", "xhigh", "max"])
def test_m4_request_options(effort: str | None) -> None:
    llm = MiniMax(
        model="MiniMax-M4",
        api_key="test-key",
        reasoning_effort=effort,
        max_tokens=262_144,
    )
    request = llm._get_model_kwargs()
    assert request.get("reasoning_effort") == effort
    assert ("reasoning_effort" in request) == (effort is not None)
    assert request["max_completion_tokens"] == 262_144
    assert "max_tokens" not in request
    assert (
        llm._get_model_kwargs(max_completion_tokens=16)["max_completion_tokens"] == 16
    )


@pytest.mark.parametrize("effort", ["none", "minimal"])
def test_m4_rejects_unsupported_effort_at_construction(effort: str) -> None:
    with pytest.raises(
        ValueError, match="MiniMax-M4 supports low, medium, high, xhigh and max"
    ):
        MiniMax(model="MiniMax-M4", api_key="test-key", reasoning_effort=effort)
    with pytest.raises(
        ValueError, match="MiniMax-M4 supports low, medium, high, xhigh and max"
    ):
        MiniMax(
            model="MiniMax-M4",
            api_key="test-key",
            additional_kwargs={"reasoning_effort": effort},
        )


@pytest.mark.parametrize("effort", ["none", "minimal", "unknown"])
def test_m4_validates_request_overrides(effort: str) -> None:
    llm = MiniMax(model="MiniMax-M4", api_key="test-key", reasoning_effort="high")
    with pytest.raises(
        ValueError, match="MiniMax-M4 supports low, medium, high, xhigh and max"
    ):
        llm._get_model_kwargs(reasoning_effort=effort)
    assert llm._get_model_kwargs(reasoning_effort="low")["reasoning_effort"] == "low"


def test_legacy_model_reports_unsupported_max_effort() -> None:
    with pytest.raises(
        ValueError, match="MiniMax-M2.7.*does not support reasoning_effort='max'"
    ):
        MiniMax(model="MiniMax-M2.7", api_key="test-key", reasoning_effort="max")
    assert (
        MiniMax(
            model="MiniMax-M2.7", api_key="test-key", reasoning_effort="minimal"
        ).reasoning_effort
        == "minimal"
    )


def test_tool_history_keeps_thinking_and_call_id() -> None:
    assistant = ChatMessage(
        role="assistant",
        blocks=[
            ThinkingBlock(content="one "),
            ThinkingBlock(content="two"),
            TextBlock(text="Checking"),
            ToolCallBlock(
                tool_call_id="call-1", tool_name="lookup", tool_kwargs={"n": 23}
            ),
        ],
    )
    wire = MiniMax(model="MiniMax-M4", api_key="test-key")._to_chat_message_dict(
        assistant
    )
    assert wire["reasoning_content"] == "one two"
    assert wire["tool_calls"][0]["id"] == "call-1"
    assert wire["content"] == "Checking"
    legacy = MiniMax(api_key="test-key", max_tokens=64)
    assert "reasoning_content" not in legacy._to_chat_message_dict(assistant)
    assert legacy._get_model_kwargs()["max_tokens"] == 64


def test_video_preserves_block_order_and_parameters() -> None:
    # A binary file object, not already base64-encoded data.
    raw = b"\x00\xffvideo"
    msg = ChatMessage(
        role="user",
        blocks=[
            TextBlock(text="Compare"),
            ImageBlock(url="https://example.org/photo.png"),
            VideoBlock(
                video=BytesIO(raw), video_mimetype="video/mp4", fps=2, detail="high"
            ),
            VideoBlock(url="https://example.org/other.mp4"),
            TextBlock(text="in order"),
        ],
    )
    content = MiniMax(model="MiniMax-M4", api_key="test-key")._to_chat_message_dict(
        msg
    )["content"]
    assert [part["type"] for part in content] == [
        "text",
        "image_url",
        "video_url",
        "video_url",
        "text",
    ]
    assert content[0]["text"] == "Compare" and content[-1]["text"] == "in order"
    assert content[2]["video_url"] == {
        "url": "data:video/mp4;base64," + b64encode(raw).decode(),
        "fps": 2,
        "detail": "high",
    }
    assert content[3]["video_url"] == {"url": "https://example.org/other.mp4"}

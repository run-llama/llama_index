from unittest.mock import MagicMock, patch

import pytest
from llama_index.core.tools.tool_spec.base import BaseToolSpec
from llama_index.tools.everyinfra import EveryInfraToolSpec


def test_class_inherits_base_tool_spec() -> None:
    assert issubclass(EveryInfraToolSpec, BaseToolSpec)
    spec = EveryInfraToolSpec(api_key="test-key")
    assert len(spec.spec_functions) == 5


def test_transcript_platform_routing() -> None:
    spec = EveryInfraToolSpec(api_key="test-key")
    with patch.object(spec, "_request", return_value={"ok": True, "text": "hello"}) as m:
        out = spec.extract_video_transcript("bilibili", "https://www.bilibili.com/video/BV1xx411c7mD")
        assert "hello" in out
        m.assert_called_once_with(
            "POST",
            "/api/v1/social",
            {"platform": "bilibili", "action": "subtitles", "params": {"url": "https://www.bilibili.com/video/BV1xx411c7mD"}},
        )


def test_pinduoduo_and_xhs_helpers() -> None:
    spec = EveryInfraToolSpec(api_key="test-key")
    with patch.object(spec, "_request", return_value={"items": []}) as m:
        spec.pinduoduo_workflow("shop_products", {"shop_id": "123"})
        spec.xiaohongshu_workflow("comments_batch", {"note_ids": ["abc"]})
        assert m.call_count == 2


def test_unsupported_transcript_platform() -> None:
    spec = EveryInfraToolSpec(api_key="test-key")
    with pytest.raises(ValueError, match="Unsupported transcript platform"):
        spec.extract_video_transcript("vimeo", "https://vimeo.com/123")


def test_web_search_strict_param_routing() -> None:
    spec = EveryInfraToolSpec(api_key="test-key")
    with patch.object(spec, "_request", return_value={"ok": True, "results": []}) as m:
        spec.web_search("AI agent benchmarks", tool="web", num=3)
        spec.web_search("https://example.com", tool="read")
        assert m.call_args_list[0].args == ("POST", "/api/v1/search", {"tool": "web", "q": "AI agent benchmarks", "num": 3})
        assert m.call_args_list[1].args == ("POST", "/api/v1/search", {"tool": "read", "url": "https://example.com"})

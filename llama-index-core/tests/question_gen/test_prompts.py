from llama_index.core.question_gen.prompts import build_tools_text
from llama_index.core.tools import ToolMetadata


def test_build_tools_text_keeps_non_ascii_descriptions() -> None:
    # Regression test for https://github.com/run-llama/llama_index/issues/24643
    tools = [
        ToolMetadata(name="passport_docs", description="여권 발급 안내 문서"),
        ToolMetadata(name="cafe_menus", description="Menus from a café"),
    ]

    tools_text = build_tools_text(tools)

    assert "여권 발급 안내 문서" in tools_text
    assert "café" in tools_text
    assert "\\u" not in tools_text

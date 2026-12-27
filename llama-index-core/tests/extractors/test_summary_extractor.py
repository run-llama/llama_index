import pytest

from llama_index.core.extractors import SummaryExtractor
from llama_index.core.llms import MockLLM
from llama_index.core.schema import NodeRelationship, RelatedNodeInfo, TextNode


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("left_source", "right_source", "share"),
    [
        ("a", "b", False),
        ("a", "a", True),
        ("a", None, False),
        (None, "b", False),
        (None, None, True),
    ],
)
async def test_adjacent_summaries_respect_document_boundaries(
    left_source: str | None, right_source: str | None, share: bool
) -> None:
    def chunk(text: str, source: str | None) -> TextNode:
        node = TextNode(text=text)
        if source is not None:
            node.relationships[NodeRelationship.SOURCE] = RelatedNodeInfo(
                node_id=source
            )
        return node

    extractor = SummaryExtractor(
        llm=MockLLM(),
        summaries=["prev", "self", "next"],
        prompt_template="{context_str}",
    )
    metadata = await extractor.aextract(
        [chunk("first", left_source), chunk("second", right_source)]
    )

    expected = [{"section_summary": "first"}, {"section_summary": "second"}]
    if share:
        expected[0]["next_section_summary"] = "second"
        expected[1]["prev_section_summary"] = "first"
    assert metadata == expected

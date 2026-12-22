import re
from typing import Any, List, Optional

import pytest

from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import MetadataMode, NodeWithScore, TextNode
from presidio_analyzer import AnalyzerEngine, RecognizerResult

import llama_index.postprocessor.presidio.base as presidio_base
from llama_index.postprocessor.presidio import PresidioPIINodePostprocessor


def test_class() -> None:
    names_of_base_classes = [b.__name__ for b in PresidioPIINodePostprocessor.__mro__]
    assert BaseNodePostprocessor.__name__ in names_of_base_classes


class FakeAnalyzer(AnalyzerEngine):
    """
    Regex-only stand-in for AnalyzerEngine, so tests need no spaCy model.
    """

    def __init__(self) -> None:
        self.languages: List[str] = []

    def analyze(
        self,
        text: str,
        language: str,
        entities: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> List[RecognizerResult]:
        self.languages.append(language)
        return [
            RecognizerResult("EMAIL_ADDRESS", m.start(), m.end(), 1.0)
            for m in re.finditer(r"\S+@\S+", text)
        ]


def _nodes(*texts: str) -> List[NodeWithScore]:
    return [NodeWithScore(node=TextNode(text=t), score=1.0) for t in texts]


def test_masks_with_provided_analyzer_and_language() -> None:
    analyzer = FakeAnalyzer()
    processor = PresidioPIINodePostprocessor(analyzer=analyzer, language="nl")

    result = processor.postprocess_nodes(_nodes("Mail jan@example.nl vandaag"))

    text = result[0].node.get_content(metadata_mode=MetadataMode.NONE)
    assert text == "Mail <EMAIL_ADDRESS_1> vandaag"
    assert analyzer.languages == ["nl"]
    assert processor.mapping == {"<EMAIL_ADDRESS_1>": "jan@example.nl"}


def test_language_defaults_to_english() -> None:
    analyzer = FakeAnalyzer()
    processor = PresidioPIINodePostprocessor(analyzer=analyzer)

    processor.postprocess_nodes(_nodes("a@example.com"))

    assert analyzer.languages == ["en"]


def test_default_engines_are_created_once(monkeypatch: pytest.MonkeyPatch) -> None:
    created: List[FakeAnalyzer] = []

    def make_analyzer() -> FakeAnalyzer:
        created.append(FakeAnalyzer())
        return created[-1]

    monkeypatch.setattr(presidio_base, "AnalyzerEngine", make_analyzer)
    processor = PresidioPIINodePostprocessor()
    assert created == []  # nothing is loaded until the first node
    assert processor._anonymizer is None
    assert processor.postprocess_nodes([]) == []
    assert created == []
    assert processor._anonymizer is None

    processor.postprocess_nodes(_nodes("a@example.com", "b@example.com"))
    anonymizer = processor._anonymizer
    assert anonymizer is not None
    processor.postprocess_nodes(_nodes("c@example.com"))
    assert processor._anonymizer is anonymizer

    assert len(created) == 1
    assert len(created[0].languages) == 3


def test_analyzer_is_not_serialized() -> None:
    processor = PresidioPIINodePostprocessor(analyzer=FakeAnalyzer(), language="nl")

    processor.postprocess_nodes(_nodes("No sensitive content"))
    data = processor.to_dict()

    assert "analyzer" not in data
    assert data["language"] == "nl"
    assert "_analyzer" not in data
    assert "_anonymizer" not in data

    restored_analyzer = FakeAnalyzer()
    restored = PresidioPIINodePostprocessor.from_dict(data, analyzer=restored_analyzer)
    restored.postprocess_nodes(_nodes("a@example.com"))
    assert restored_analyzer.languages == ["nl"]


def test_analyzer_is_not_in_json_schema() -> None:
    schema = PresidioPIINodePostprocessor.model_json_schema()

    assert schema["properties"]["language"]["default"] == "en"
    assert "analyzer" not in schema["properties"]
    assert "_analyzer" not in schema["properties"]
    assert "_anonymizer" not in schema["properties"]

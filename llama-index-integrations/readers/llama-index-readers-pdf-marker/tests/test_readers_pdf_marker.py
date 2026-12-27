from pathlib import Path
from typing import Any, Dict, List

import pytest

from llama_index.core.readers.base import BaseReader
from llama_index.readers.pdf_marker import PDFMarkerReader
from llama_index.readers.pdf_marker.base import _compute_page_range


def test_class() -> None:
    names_of_base_classes = [b.__name__ for b in PDFMarkerReader.__mro__]
    assert BaseReader.__name__ in names_of_base_classes


@pytest.mark.parametrize(
    ("start_page", "max_pages", "expected"),
    [
        (None, None, None),
        (0, None, None),
        (None, 2, [0, 1]),
        (1, None, [1, 2, 3, 4]),
        (1, 2, [1, 2]),
        (3, 10, [3, 4]),
    ],
)
def test_compute_page_range(start_page, max_pages, expected) -> None:
    assert _compute_page_range(5, start_page, max_pages) == expected


def test_compute_page_range_rejects_out_of_range_start() -> None:
    with pytest.raises(ValueError):
        _compute_page_range(5, 5, None)


class _FakeConverter:
    calls: List[Dict[str, Any]] = []

    def __init__(self, artifact_dict: Dict[str, Any], config: Dict[str, Any]) -> None:
        self.artifact_dict = artifact_dict
        self.config = config

    def __call__(self, filepath: str) -> Any:
        from marker.renderers.markdown import MarkdownOutput

        _FakeConverter.calls.append({"filepath": filepath, "config": self.config})
        return MarkdownOutput(markdown="# Title\n\nbody", images={}, metadata={})


@pytest.fixture
def fake_marker(monkeypatch: pytest.MonkeyPatch) -> List[int]:
    """Replace marker's model loading and conversion so no models are downloaded."""
    import marker.converters.pdf
    import marker.models

    model_loads: List[int] = []

    def fake_create_model_dict() -> Dict[str, Any]:
        model_loads.append(1)
        return {"fake": "models"}

    _FakeConverter.calls = []
    monkeypatch.setattr(marker.models, "create_model_dict", fake_create_model_dict)
    monkeypatch.setattr(marker.converters.pdf, "PdfConverter", _FakeConverter)
    monkeypatch.setattr(
        "llama_index.readers.pdf_marker.base._pdf_page_count", lambda file: 5
    )
    return model_loads


def test_load_data(fake_marker: List[int]) -> None:
    reader = PDFMarkerReader()
    docs = reader.load_data(Path("doc.pdf"), extra_info={"source": "doc.pdf"})

    assert len(docs) == 1
    assert docs[0].text == "# Title\n\nbody"
    assert docs[0].metadata == {"source": "doc.pdf"}
    assert _FakeConverter.calls == [{"filepath": "doc.pdf", "config": {}}]

    # Models are loaded once per reader and reused.
    reader.load_data(Path("doc.pdf"))
    assert fake_marker == [1]


def test_load_data_page_range(fake_marker: List[int]) -> None:
    PDFMarkerReader().load_data(Path("doc.pdf"), start_page=2, max_pages=2)
    assert _FakeConverter.calls[0]["config"] == {"page_range": [2, 3]}


def test_load_data_ignored_params_warn(fake_marker: List[int]) -> None:
    reader = PDFMarkerReader()
    with pytest.warns(DeprecationWarning):
        reader.load_data(Path("doc.pdf"), langs=["English"])
    with pytest.warns(DeprecationWarning):
        reader.load_data(Path("doc.pdf"), batch_multiplier=4)

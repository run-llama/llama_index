import json
from pathlib import Path
from unittest.mock import patch

from llama_index.core.readers.base import BaseReader
from llama_index.readers.json import JSONReader


def test_class():
    names_of_base_classes = [b.__name__ for b in JSONReader.__mro__]
    assert BaseReader.__name__ in names_of_base_classes


def test_traversal_without_collapse(tmp_path: Path) -> None:
    path = tmp_path / "items.json"
    path.write_text('{"items": [{"tags": ["one", "two"]}]}', encoding="utf-8")
    reader = JSONReader(levels_back=0)
    with patch("llama_index.readers.json.base.json", wraps=json) as serializer:
        (doc,) = reader.load_data(str(path), extra_info={"source": "items"})
        serializer.dumps.assert_not_called()

    assert doc.text == "items tags one\nitems tags two"
    assert doc.metadata == {"source": "items"}


def test_nested_collapse_threshold(tmp_path: Path) -> None:
    path = tmp_path / "items.json"
    path.write_text('{"items": ["one"]}', encoding="utf-8")
    threshold = len('["one"]')
    reader = JSONReader(levels_back=0, collapse_length=threshold)
    assert reader.load_data(str(path))[0].text == 'items ["one"]'

    reader = JSONReader(levels_back=0, collapse_length=threshold - 1)
    assert reader.load_data(str(path))[0].text == "items one"

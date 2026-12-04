import pytest

from llama_index.core.readers.base import BaseReader
from llama_index.readers.json import JSONReader


def test_class():
    names_of_base_classes = [b.__name__ for b in JSONReader.__mro__]
    assert BaseReader.__name__ in names_of_base_classes


@pytest.mark.parametrize("is_jsonl", [False, True])
def test_clean_json_none_uses_default_without_dropping_documents(tmp_path, is_jsonl):
    input_path = tmp_path / ("records.jsonl" if is_jsonl else "records.json")
    data = '{"title": "First"}\n'
    if is_jsonl:
        data += '{"title": "Second"}\n'
    input_path.write_text(data, encoding="utf-8")

    ordinary = JSONReader(is_jsonl=is_jsonl).load_data(str(input_path))
    explicit_none = JSONReader(is_jsonl=is_jsonl, clean_json=None).load_data(
        str(input_path)
    )
    uncleaned = JSONReader(is_jsonl=is_jsonl, clean_json=False).load_data(
        str(input_path)
    )

    assert [doc.text for doc in explicit_none] == [doc.text for doc in ordinary]
    assert len(ordinary) == len(uncleaned) == (2 if is_jsonl else 1)
    assert "First" in ordinary[0].text
    assert uncleaned[0].text == '{"title": "First"}'

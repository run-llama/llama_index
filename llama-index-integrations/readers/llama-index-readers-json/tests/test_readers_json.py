from llama_index.core.readers.base import BaseReader
from llama_index.readers.json import JSONReader


def test_class():
    names_of_base_classes = [b.__name__ for b in JSONReader.__mro__]
    assert BaseReader.__name__ in names_of_base_classes


def test_json_reader_utf8_with_bom(tmp_path):
    file_path = tmp_path / "bom.json"
    file_path.write_text('{"greeting": "hello"}', encoding="utf-8-sig")

    docs = JSONReader().load_data(str(file_path))
    assert len(docs) == 1
    assert '"greeting": "hello"' in docs[0].text


def test_json_reader_custom_encoding_gbk(tmp_path):
    file_path = tmp_path / "gbk.json"
    file_path.write_text('{"city": "北京"}', encoding="gbk")

    docs = JSONReader(encoding="gbk").load_data(str(file_path))
    assert len(docs) == 1
    assert "北京" in docs[0].text


def test_json_reader_custom_encoding_utf16(tmp_path):
    file_path = tmp_path / "utf16.json"
    file_path.write_text('{"name": "llama"}', encoding="utf-16")

    docs = JSONReader(encoding="utf-16").load_data(str(file_path))
    assert len(docs) == 1
    assert "llama" in docs[0].text


def test_json_reader_jsonl_with_bom(tmp_path):
    file_path = tmp_path / "bom.jsonl"
    file_path.write_text('{"a": 1}\n{"b": 2}\n', encoding="utf-8-sig")

    docs = JSONReader(is_jsonl=True).load_data(str(file_path))
    assert len(docs) == 2

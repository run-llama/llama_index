from llama_index.core.readers.base import BaseReader
from llama_index.readers.json import JSONReader


def test_class():
    names_of_base_classes = [b.__name__ for b in JSONReader.__mro__]
    assert BaseReader.__name__ in names_of_base_classes


def test_clean_json_none(tmp_path):
    file_name = tmp_path / "test_none.json"

    with open(file_name, "w", encoding="utf-8") as f:
        f.write('{"name": "Aryan"}')

    reader = JSONReader(clean_json=None)
    data = reader.load_data(str(file_name))

    assert len(data) == 1

"""Test file reader."""

import json
import sys
from tempfile import TemporaryDirectory

import pytest
from llama_index.core.readers.json import JSONReader


def test_basic() -> None:
    """Test JSON reader in basic mode."""
    with TemporaryDirectory() as tmp_dir:
        file_name = f"{tmp_dir}/test1.json"

        with open(file_name, "w", encoding="utf-8") as f:
            f.write('{"test1": "test1"}')

        reader = JSONReader()
        data = reader.load_data(file_name)
        assert len(data) == 1
        assert isinstance(data[0].get_content(), str)
        assert data[0].get_content().index("test1") is not None


def test_levels_back0() -> None:
    """Test JSON reader using the levels_back function."""
    with TemporaryDirectory() as tmp_dir:
        file_name = f"{tmp_dir}/test2.json"
        with open(file_name, "w", encoding="utf-8") as f:
            f.write('{ "a": { "b": ["c"] } }')

        reader1 = JSONReader(levels_back=0)
        data1 = reader1.load_data(file_name)
        assert data1[0].get_content() == "a b c"

        reader2 = JSONReader(levels_back=1)
        data2 = reader2.load_data(file_name)
        assert data2[0].get_content() == "b c"


def test_collapse_length() -> None:
    """Test JSON reader using the collapse_length function."""
    with TemporaryDirectory() as tmp_dir:
        file_name = f"{tmp_dir}/test3.json"
        with open(file_name, "w", encoding="utf-8") as f:
            f.write('{ "a": { "b": "c" } }')

        reader1 = JSONReader(levels_back=0, collapse_length=100)
        data1 = reader1.load_data(file_name)
        assert isinstance(data1[0].get_content(), str)
        assert data1[0].get_content().index('"a":') is not None

        reader2 = JSONReader(levels_back=0, collapse_length=10)
        data2 = reader2.load_data(file_name)
        assert isinstance(data2[0].get_content(), str)
        assert data2[0].get_content().index("a ") is not None


def test_jsonl() -> None:
    """Test JSON reader using the is_jsonl function."""
    with TemporaryDirectory() as tmp_dir:
        file_name = f"{tmp_dir}/test4.json"
        with open(file_name, "w", encoding="utf-8") as f:
            f.write('{"test1": "test1"}\n{"test2": "test2"}\n{"test3": "test3"}\n')

        reader = JSONReader(is_jsonl=True)
        data = reader.load_data(file_name)
        assert len(data) == 3
        assert isinstance(data[0].get_content(), str)
        assert data[0].get_content().index("test1") is not None
        assert isinstance(data[1].get_content(), str)
        assert data[1].get_content().index("test2") is not None
        assert isinstance(data[2].get_content(), str)
        assert data[2].get_content().index("test3") is not None


def test_clean_json() -> None:
    """Test JSON reader using the clean_json function."""
    with TemporaryDirectory() as tmp_dir:
        file_name = f"{tmp_dir}/test5.json"
        with open(file_name, "w", encoding="utf-8") as f:
            f.write('{ "a": { "b": "c" } }')

        # If levels back is set clean_json is ignored
        reader1 = JSONReader(levels_back=0, clean_json=False)
        data1 = reader1.load_data(file_name)
        assert data1[0].get_content() == "a b c"

        # If clean_json is false the full json should be contained in a document
        reader1 = JSONReader(clean_json=False)
        data1 = reader1.load_data(file_name)
        assert data1[0].get_content() == '{"a": {"b": "c"}}'

        # If clean_json is True the full json should be contained in a document
        reader1 = JSONReader(clean_json=True)
        data1 = reader1.load_data(file_name)
        assert data1[0].get_content() == '"a": {\n"b": "c"'


def test_max_recursion_attack(tmp_path):
    original_limit = sys.getrecursionlimit()
    try:
        nested_dict = {}
        current_level = nested_dict
        sys.setrecursionlimit(5000)

        for i in range(1, 2001):  # Create 2000 levels of nesting
            if i == 2000:
                current_level[f"level{i}"] = "final_value"
            else:
                current_level[f"level{i}"] = {}
                current_level = current_level[f"level{i}"]

        file_name = tmp_path / "test_nested.json"
        with open(file_name, "w", encoding="utf-8") as f:
            f.write(json.dumps(nested_dict))

        # Force a recursion error
        sys.setrecursionlimit(500)
        reader = JSONReader(levels_back=1)
        with pytest.warns(UserWarning):
            data = reader.load_data(file_name)
            assert data == []

    finally:
        sys.setrecursionlimit(original_limit)


@pytest.mark.parametrize(
    ("encoding", "reader_kwargs"),
    [
        ("utf-8", {}),
        ("utf-8-sig", {}),
        ("gbk", {"encoding": "gbk"}),
        ("utf-16", {"encoding": "utf-16"}),
    ],
)
def test_encoding(tmp_path, encoding, reader_kwargs) -> None:
    """BOM/GBK/UTF-16 files load; plain UTF-8 default behavior is unchanged."""
    file_name = tmp_path / "test_encoding.json"
    file_name.write_bytes('{"name": "中文"}'.encode(encoding))

    reader = JSONReader(clean_json=False, **reader_kwargs)
    data = reader.load_data(str(file_name))
    assert len(data) == 1
    assert json.loads(data[0].get_content()) == {"name": "中文"}


def test_encoding_jsonl_with_bom(tmp_path) -> None:
    """JSONL with a UTF-8 BOM loads with the default encoding."""
    file_name = tmp_path / "test_encoding.jsonl"
    file_name.write_bytes('{"a": 1}\n{"b": 2}\n'.encode("utf-8-sig"))

    reader = JSONReader(is_jsonl=True, clean_json=False)
    data = reader.load_data(str(file_name))
    assert len(data) == 2


def test_jsonl_skips_blank_and_bom_only_lines(tmp_path) -> None:
    """Blank and BOM-only JSONL lines are skipped instead of failing."""
    file_name = tmp_path / "test_blank_lines.jsonl"
    file_name.write_bytes('{"a": 1}\n\n   \n\ufeff\n{"b": 2}\n'.encode("utf-8"))

    reader = JSONReader(is_jsonl=True, clean_json=False)
    data = reader.load_data(str(file_name))
    assert len(data) == 2
    assert json.loads(data[0].get_content()) == {"a": 1}
    assert json.loads(data[1].get_content()) == {"b": 2}


def test_encoding_with_default_clean_json(tmp_path) -> None:
    """Encoding support also works with the default clean_json=True."""
    file_name = tmp_path / "test_encoding_clean.json"
    file_name.write_bytes('{"name": "中文"}'.encode("gbk"))

    reader = JSONReader(encoding="gbk")
    data = reader.load_data(str(file_name))
    assert len(data) == 1
    assert data[0].get_content() == '"name": "中文"'


@pytest.mark.parametrize(
    ("bom", "encoding"),
    [(b"\xff\xfe", "utf-16le"), (b"\xfe\xff", "utf-16be")],
)
def test_encoding_utf16_explicit_with_bom(tmp_path, bom, encoding) -> None:
    """Explicit utf-16le/be still loads a file that carries a BOM."""
    file_name = tmp_path / "test_encoding.json"
    file_name.write_bytes(bom + '{"name": "中文"}'.encode(encoding))

    reader = JSONReader(clean_json=False, encoding=encoding)
    data = reader.load_data(str(file_name))
    assert len(data) == 1
    assert json.loads(data[0].get_content()) == {"name": "中文"}

"""PandasExcelReader tests."""

from pathlib import Path

from openpyxl import Workbook

from llama_index.readers.file.tabular.base import PandasExcelReader


def _write_workbook(path: Path) -> None:
    """Two rows: an integer cell and a blank cell in a nullable Int64 column."""
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(["item", "units"])
    sheet.append(["Apples", 3])
    sheet.append(["Pears", None])
    workbook.save(path)


def test_load_data_renders_blank_cells_in_nullable_int_columns(tmp_path: Path) -> None:
    """Blank cells in an Int64 column render as empty text instead of raising."""
    file_path = tmp_path / "inventory.xlsx"
    _write_workbook(file_path)
    config = {"dtype": {"units": "Int64"}}

    reader = PandasExcelReader(sheet_name=0, pandas_config=config)
    documents = reader.load_data(file_path)

    assert documents[0].text == "item: Apples, units: 3\nitem: Pears, units: "


def test_load_data_all_sheets_renders_blank_cells_in_nullable_int_columns(
    tmp_path: Path,
) -> None:
    """The all-sheets path renders blank cells the same way as a single sheet."""
    file_path = tmp_path / "inventory.xlsx"
    _write_workbook(file_path)
    config = {"dtype": {"units": "Int64"}}

    reader = PandasExcelReader(pandas_config=config)
    documents = reader.load_data(file_path)

    assert documents[0].text == "item: Apples, units: 3\nitem: Pears, units: "


def test_load_data_renders_float_nan_as_empty_text(tmp_path: Path) -> None:
    """NaN in a default float column keeps the historical empty-text rendering."""
    file_path = tmp_path / "inventory.xlsx"
    _write_workbook(file_path)
    reader = PandasExcelReader(sheet_name=0)

    documents = reader.load_data(file_path)

    assert documents[0].text == "item: Apples, units: 3.0\nitem: Pears, units: "

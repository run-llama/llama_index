"""Test tabular (pandas excel) reader."""

from pathlib import Path
from tempfile import TemporaryDirectory

from openpyxl import Workbook

from llama_index.readers.file import PandasExcelReader


def _write_workbook(path: Path) -> None:
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(["item", "units"])
    sheet.append(["Apples", 3])
    sheet.append(["Pears", None])
    workbook.save(path)


def test_blank_cell_in_nullable_int_column() -> None:
    """Blank cells in an Int64 column should render as empty text, not raise."""
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "inventory.xlsx"
        _write_workbook(path)
        config = {"dtype": {"units": "Int64"}}

        reader = PandasExcelReader(sheet_name=0, pandas_config=config)
        text = reader.load_data(path)[0].text
        assert "units: 3" in text
        assert "units: \n" in text or text.endswith("units: ")

        reader_all = PandasExcelReader(sheet_name=None, pandas_config=config)
        text_all = reader_all.load_data(path)[0].text
        assert "units: 3" in text_all

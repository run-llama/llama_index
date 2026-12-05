from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from llama_index.readers.file.tabular import base


@pytest.mark.parametrize("sheet_name", [0, None])
@pytest.mark.parametrize("concat_rows", [True, False])
def test_excel_reader_renders_blank_nullable_integer_cells(
    monkeypatch: pytest.MonkeyPatch,
    sheet_name: int | None,
    concat_rows: bool,
) -> None:
    frame = pd.DataFrame(
        {"item": ["Apples", "Pears"], "units": pd.array([3, None], dtype="Int64")}
    )
    sheets = {"Sheet1": frame} if sheet_name is None else frame
    read_excel = Mock(return_value=sheets)
    monkeypatch.setattr(base, "importlib", Mock())
    monkeypatch.setattr(base.pd, "read_excel", read_excel)

    path = Path("inventory.xlsx")
    config = {"dtype": {"units": "Int64"}}
    reader = base.PandasExcelReader(
        sheet_name=sheet_name, concat_rows=concat_rows, pandas_config=config
    )

    docs = reader.load_data(path)

    read_excel.assert_called_once_with(path, sheet_name, **config)
    rows = ["item: Apples, units: 3", "item: Pears, units: "]
    assert [doc.text for doc in docs] == (["\n".join(rows)] if concat_rows else rows)


def test_excel_reader_renders_blank_arrow_integer_cells(tmp_path: Path) -> None:
    pytest.importorskip("openpyxl")
    pytest.importorskip("pyarrow")
    path = tmp_path / "inventory.xlsx"
    pd.DataFrame({"item": ["Apples", "Pears"], "units": [3, None]}).to_excel(
        path, index=False, engine="openpyxl"
    )

    reader = base.PandasExcelReader(pandas_config={"dtype_backend": "pyarrow"})

    assert [doc.text for doc in reader.load_data(path)] == [
        "item: Apples, units: 3\nitem: Pears, units: "
    ]


def test_excel_reader_propagates_unrelated_fill_value_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = pd.DataFrame({"item": ["Apples"]})
    monkeypatch.setattr(frame, "fillna", Mock(side_effect=ValueError("invalid fill")))
    monkeypatch.setattr(base, "importlib", Mock())
    monkeypatch.setattr(base.pd, "read_excel", Mock(return_value=frame))

    with pytest.raises(ValueError, match="invalid fill"):
        base.PandasExcelReader(sheet_name=0).load_data(Path("inventory.xlsx"))

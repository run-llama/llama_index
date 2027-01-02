import csv

import pytest

from llama_index.readers.file.tabular import CSVReader


@pytest.mark.parametrize("ending", ["\r", "\r\n", "\n"])
@pytest.mark.parametrize("concat_rows", [True, False])
def test_csv_reader_preserves_quoted_line_endings(tmp_path, ending, concat_rows):
    path = tmp_path / "notes.csv"
    note = f"first{ending}second"
    path.write_bytes(f'1,"{note}"\r\n2,last\r\n'.encode())

    documents = CSVReader(concat_rows=concat_rows).load_data(path)
    rows = [f"1, {note}", "2, last"]
    assert [doc.text for doc in documents] == (
        ["\n".join(rows)] if concat_rows else rows
    )


def test_csv_reader_round_trip_by_id(tmp_path):
    """Optional full-file check when Rowfox is installed in the test environment."""
    rowfox = pytest.importorskip("rowfox.core")
    source = tmp_path / "source.csv"
    actual = tmp_path / "actual.csv"
    with source.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "note"])
        for index, ending in enumerate(["\r", "\r\n", "\n"]):
            writer.writerow([index, f'first, "quoted"{ending}second'])

    documents = CSVReader(concat_rows=False).load_data(source)
    with actual.open("w", newline="") as stream:
        writer = csv.writer(stream)
        # Only split after the numeric ID. Notes may contain the same separator.
        for doc in documents:
            writer.writerow(doc.text.split(", ", 1))

    report = rowfox.compare_files(str(source), str(actual), "id", [])
    assert report["status"] == "PASS", report["findings"]

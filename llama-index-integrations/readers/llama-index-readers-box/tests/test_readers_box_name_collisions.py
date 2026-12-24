"""Test that downloading files preserves their identity across name collisions."""

import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from box_sdk_gen import File
from box_sdk_gen.serialization import deserialize

from llama_index.readers.box import BoxReader
from llama_index.readers.box.BoxAPI.box_api import download_file_by_id


def _make_file(file_id: str, name: str, parent: str) -> File:
    user = {"type": "user", "id": "10", "name": "Test", "login": "test@example.com"}
    timestamp = "2026-01-01T00:00:00Z"
    return deserialize(
        {
            "type": "file",
            "id": file_id,
            "name": name,
            "description": "fixture",
            "size": 11,
            "path_collection": {
                "total_count": 1,
                "entries": [{"type": "folder", "id": parent, "name": parent}],
            },
            "parent": {"type": "folder", "id": parent, "name": parent},
            "created_at": timestamp,
            "modified_at": timestamp,
            "content_created_at": timestamp,
            "content_modified_at": timestamp,
            "created_by": user,
            "modified_by": user,
            "owned_by": user,
            "item_status": "active",
        },
        File,
    )


@pytest.fixture(params=[False, True], ids=["different_names", "same_name"])
def box_files(request: pytest.FixtureRequest) -> list[File]:
    return [
        _make_file("101", "report.txt", "2025"),
        _make_file("102", "report.txt" if request.param else "other.txt", "2026"),
    ]


@pytest.fixture()
def mock_box_client(box_files: list[File]) -> MagicMock:
    client = MagicMock()
    client.with_extra_headers.return_value = client
    by_id = {file.id: file for file in box_files}
    client.files.get_file_by_id.side_effect = by_id.__getitem__
    client.downloads.download_file.side_effect = lambda file_id: io.BytesIO(
        f"content-{file_id}".encode()
    )
    client.folders.get_folder_by_id.side_effect = lambda folder_id: SimpleNamespace(
        id=folder_id
    )
    contents = {
        "root": [
            SimpleNamespace(type="folder", id="2025"),
            SimpleNamespace(type="folder", id="2026"),
        ],
        "2025": [box_files[0]],
        "2026": [box_files[1]],
    }
    client.folders.get_folder_items.side_effect = lambda folder_id: SimpleNamespace(
        entries=contents[folder_id]
    )
    return client


def test_download_preserves_files(
    tmp_path: Path, mock_box_client: MagicMock, box_files: list[File]
) -> None:
    paths = [
        Path(download_file_by_id(mock_box_client, file, str(tmp_path)))
        for file in box_files
    ]
    assert len(set(paths)) == len(box_files)
    for path, file in zip(paths, box_files):
        assert path.name == file.name
        assert path.read_text() == f"content-{file.id}"


@pytest.mark.parametrize("recursive", [False, True], ids=["file_ids", "folder"])
def test_reader_preserves_files_and_metadata(
    mock_box_client: MagicMock, box_files: list[File], recursive: bool
) -> None:
    reader = BoxReader(box_client=mock_box_client)
    if recursive:
        documents = reader.load_data(folder_id="root", is_recursive=True)
        mock_box_client.folders.get_folder_items.assert_any_call("2025")
        mock_box_client.folders.get_folder_items.assert_any_call("2026")
    else:
        documents = reader.load_data(file_ids=[file.id for file in box_files])

    assert len(documents) == len(box_files)
    documents_by_id = {
        document.metadata["box_file_id"]: document for document in documents
    }
    assert set(documents_by_id) == {file.id for file in box_files}
    for file in box_files:
        document = documents_by_id[file.id]
        assert document.text == f"content-{file.id}"
        assert document.metadata["name"] == file.name
        assert document.metadata["parent"] == file.parent.id

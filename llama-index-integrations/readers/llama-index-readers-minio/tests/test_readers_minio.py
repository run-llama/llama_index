from pathlib import Path

from llama_index.core.readers.base import BaseReader
from llama_index.readers.minio import BotoMinioReader, MinioReader


def test_class():
    names_of_base_classes = [b.__name__ for b in BotoMinioReader.__mro__]
    assert BaseReader.__name__ in names_of_base_classes

    names_of_base_classes = [b.__name__ for b in MinioReader.__mro__]
    assert BaseReader.__name__ in names_of_base_classes


def test_verify_defaults_to_true():
    reader = BotoMinioReader(bucket="test-bucket")
    assert reader.verify is True


def test_verify_can_be_disabled_explicitly():
    reader = BotoMinioReader(bucket="test-bucket", verify=False)
    assert reader.verify is False


def test_minio_reader_preserves_same_named_objects(monkeypatch):
    object_contents = {
        "contracts/2025/report.txt": "2025 report",
        "contracts/2026/report.txt": "2026 report",
        "config/.env": "SECRET=1",
    }
    downloaded_paths = []

    class FakeObject:
        def __init__(self, object_name):
            self.object_name = object_name

    class FakeMinio:
        def __init__(self, *args, **kwargs):
            pass

        def list_objects(self, bucket_name, prefix, recursive):
            return [FakeObject(object_name) for object_name in object_contents]

        def fget_object(self, bucket_name, object_name, file_path):
            downloaded_paths.append(Path(file_path))
            Path(file_path).write_text(object_contents[object_name])

    monkeypatch.setattr("minio.Minio", FakeMinio)

    documents = MinioReader(
        bucket="documents",
        minio_endpoint="example.invalid",
    ).load_data()

    # Both same-named objects are kept, each staged separately under its own name,
    # and the hidden object is still skipped as before.
    assert sorted(document.text for document in documents) == [
        "2025 report",
        "2026 report",
    ]
    assert {document.metadata["file_name"] for document in documents} == {"report.txt"}
    assert len({path.parent for path in downloaded_paths}) == len(object_contents)

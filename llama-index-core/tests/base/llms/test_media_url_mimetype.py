import pytest

from llama_index.core.base.llms.types import (
    AudioBlock,
    DocumentBlock,
    ImageBlock,
    VideoBlock,
)


@pytest.mark.parametrize(
    "suffix", ["", "?download=1", "#preview", "?token=signature.txt#preview"]
)
@pytest.mark.parametrize(
    ("block_type", "extension", "attribute", "expected"),
    [
        (ImageBlock, "png", "image_mimetype", "image/png"),
        (AudioBlock, "wav", "format", "wav"),
        (VideoBlock, "mp4", "video_mimetype", "video/mp4"),
        (DocumentBlock, "pdf", "document_mimetype", "application/pdf"),
    ],
)
def test_media_type_uses_url_path(
    block_type, extension, attribute, expected, suffix
) -> None:
    url = f"https://example.com/media/file.{extension}{suffix}"

    block = block_type(url=url)

    assert getattr(block, attribute) == expected
    assert str(block.url) == url


def test_document_format_ignores_url_query_and_fragment() -> None:
    block = DocumentBlock(url="https://example.com/report.pdf?download=true#page=2")

    assert block.guess_format() == "pdf"


def test_local_document_filename_keeps_question_mark() -> None:
    block = DocumentBlock(path="report.pdf?download.txt")

    assert block.guess_format() == "txt"

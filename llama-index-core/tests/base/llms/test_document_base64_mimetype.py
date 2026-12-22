import base64

import pytest

from llama_index.core.base.llms.types import DocumentBlock

PDF_BYTES = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF\n"


@pytest.mark.parametrize("encoded", [False, True])
def test_document_detects_pdf_before_building_inline_url(encoded: bool) -> None:
    payload = base64.b64encode(PDF_BYTES) if encoded else PDF_BYTES

    block = DocumentBlock(data=payload)

    assert block.document_mimetype == "application/pdf"
    assert block.resolve_document().read() == PDF_BYTES
    assert block.inline_url() == (
        "data:application/pdf;base64," + base64.b64encode(PDF_BYTES).decode()
    )


def test_document_keeps_explicit_mimetype_for_encoded_data() -> None:
    block = DocumentBlock(
        data=base64.b64encode(PDF_BYTES), document_mimetype="application/custom"
    )

    assert block.document_mimetype == "application/custom"


def test_document_does_not_guess_type_for_unknown_encoded_data() -> None:
    block = DocumentBlock(data=base64.b64encode(b"unknown document contents"))

    assert block.document_mimetype is None
    assert block.resolve_document().read() == b"unknown document contents"

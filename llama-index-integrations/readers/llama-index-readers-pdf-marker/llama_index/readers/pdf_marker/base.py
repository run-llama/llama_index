"""PDF Marker reader."""

import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

from llama_index.core.readers.base import BaseReader
from llama_index.core.schema import Document

_DEFAULT_BATCH_MULTIPLIER = 2


def _compute_page_range(
    page_count: int, start_page: Optional[int], max_pages: Optional[int]
) -> Optional[List[int]]:
    """
    Translate the legacy ``start_page``/``max_pages`` arguments into a page range.

    Mirrors marker-pdf 0.2.x semantics: ``start_page`` is a 0-based page index
    and ``max_pages`` is clamped to the pages remaining after ``start_page``.
    Returns ``None`` when the whole document should be converted.
    """
    if not start_page and not max_pages:
        return None

    start = start_page or 0
    if start < 0 or start >= page_count:
        raise ValueError(
            f"start_page must be between 0 and {page_count - 1}, got {start_page}."
        )

    remaining = page_count - start
    count = min(max_pages, remaining) if max_pages else remaining
    return list(range(start, start + count))


def _pdf_page_count(file: Path) -> int:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(file))
    try:
        return len(pdf)
    finally:
        pdf.close()


class PDFMarkerReader(BaseReader):
    """
    PDF Marker Reader. Reads a pdf to markdown format and tables with layout.

    Uses marker-pdf 2.x (``PdfConverter`` + ``create_model_dict``). Models are
    loaded lazily on the first ``load_data`` call and reused by later calls on
    the same reader instance.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._model_dict: Optional[Dict[str, Any]] = None

    def _get_model_dict(self) -> Dict[str, Any]:
        if self._model_dict is None:
            from marker.models import create_model_dict

            self._model_dict = create_model_dict()
        return self._model_dict

    def load_data(
        self,
        file: Path,
        max_pages: int = None,
        langs: List[str] = None,
        batch_multiplier: int = _DEFAULT_BATCH_MULTIPLIER,
        start_page: int = None,
        extra_info: Optional[Dict] = None,
    ) -> List[Document]:
        """
        Load data from PDF
        Args:
            file (Path): Path for the PDF file.
            max_pages (int): is the maximum number of pages to process. Omit this to convert the entire document.
            langs (List[str]): Deprecated and ignored. marker-pdf 2.x detects languages automatically.
            batch_multiplier (int): Deprecated and ignored. marker-pdf 2.x sizes its batches automatically.
            start_page (int): Start page (0-based) for conversion.
            extra_info (Dict): Metadata to attach to the returned Document.

        Returns:
            List[Document]: List of documents.

        """
        from marker.converters.pdf import PdfConverter
        from marker.output import text_from_rendered

        if langs is not None:
            warnings.warn(
                "`langs` is ignored: marker-pdf 2.x detects languages automatically.",
                DeprecationWarning,
                stacklevel=2,
            )
        if batch_multiplier != _DEFAULT_BATCH_MULTIPLIER:
            warnings.warn(
                "`batch_multiplier` is ignored: marker-pdf 2.x sizes its batches "
                "automatically.",
                DeprecationWarning,
                stacklevel=2,
            )

        config: Dict[str, Any] = {}
        if start_page or max_pages:
            page_range = _compute_page_range(
                _pdf_page_count(file), start_page, max_pages
            )
            if page_range is not None:
                config["page_range"] = page_range

        converter = PdfConverter(
            artifact_dict=self._get_model_dict(),
            config=config,
        )
        rendered = converter(str(file))
        full_text, _, _ = text_from_rendered(rendered)

        doc = Document(text=full_text, extra_info=extra_info or {})

        return [doc]

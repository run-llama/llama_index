# LlamaIndex Readers Integration: Pdf-Marker

Uses the [pdf-marker](https://github.com/VikParuchuri/marker/) library to extract the content of a PDF file.

From the original README:

Marker converts PDF to markdown quickly and accurately.

- Supports a wide range of documents (optimized for books and scientific papers)
- Supports all languages
- Removes headers/footers/other artifacts
- Formats tables and code blocks
- Extracts and saves images along with the markdown
- Converts most equations to latex
- Works on GPU, CPU, or MPS

## Usage

Here's an example usage of the PDFMarkerReader.

```python
from llama_index.readers.pdf_marker import PDFMarkerReader
from pathlib import Path

path = Path("/path/to/pdf")
reader = PDFMarkerReader()
documents = reader.load_data(path)

# Convert a slice of the document: start_page is 0-based.
documents = reader.load_data(path, start_page=2, max_pages=5)
```

This reader uses marker-pdf 2.x (`PdfConverter`). Models are loaded on the first
`load_data` call and reused for later calls on the same reader instance.

The `langs` and `batch_multiplier` arguments are still accepted for backwards
compatibility but are ignored: marker-pdf 2.x detects languages and sizes its
batches automatically. Passing them emits a `DeprecationWarning`.

## License

The marker-pdf library is licensed under the GPL-3.0 license (see https://github.com/VikParuchuri/marker), meaning that you may copy, distribute and modify the software as long as you track changes/dates in source files.
Any modifications to or software including (via compiler) GPL-licensed code must also be made available under the GPL along with build & install instructions.

There is also commercial usage limitations (see https://github.com/VikParuchuri/marker?tab=readme-ov-file#commercial-usage).

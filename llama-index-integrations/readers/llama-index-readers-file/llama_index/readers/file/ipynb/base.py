from pathlib import Path
from typing import Dict, List, Optional
from fsspec import AbstractFileSystem

from llama_index.core.readers.base import BaseReader
from llama_index.core.schema import Document


class IPYNBReader(BaseReader):
    """
    Read notebook cell content without requiring the cells to be executed.

    Nonempty cells become separate documents, or one joined document when
    ``concatenate`` is enabled. Code is converted with nbconvert's script exporter.
    """

    def __init__(
        self,
        parser_config: Optional[Dict] = None,
        concatenate: bool = False,
    ):
        """Init params."""
        self._parser_config = parser_config
        self._concatenate = concatenate

    def load_data(
        self,
        file: Path,
        extra_info: Optional[Dict] = None,
        fs: Optional[AbstractFileSystem] = None,
    ) -> List[Document]:
        """Parse file."""
        try:
            import nbconvert
            import nbformat
            from traitlets.config import Config
        except ImportError:
            raise ImportError("Please install nbconvert 'pip install nbconvert' ")

        if fs:
            with fs.open(file, encoding="utf-8") as f:
                notebook = nbformat.read(f, as_version=4)
        else:
            with file.open(encoding="utf-8") as f:
                notebook = nbformat.read(f, as_version=4)

        config = Config({"TemplateExporter": {"exclude_input_prompt": True}})
        exporter = nbconvert.exporters.ScriptExporter(config=config)
        cell_notebook = nbformat.v4.new_notebook(metadata=notebook.metadata)
        # Remove the script header without treating prompt-like source as a boundary.
        header = exporter.from_notebook_node(cell_notebook)[0]
        splits = []
        for cell in notebook.cells:
            if not cell.source.strip():
                continue
            cell_notebook.cells = [cell]
            text = exporter.from_notebook_node(cell_notebook)[0].removeprefix(header)
            # The plain script template omits Markdown for non-Python notebooks.
            if (
                cell.cell_type == "markdown"
                and not text.strip()
                and not cell.metadata.get("transient", {}).get("remove_source", False)
            ):
                text = cell.source
            if text.strip():
                splits.append(text.strip("\n"))

        if self._concatenate:
            docs = [Document(text="\n\n".join(splits), metadata=extra_info or {})]
        else:
            docs = [Document(text=s, metadata=extra_info or {}) for s in splits]
        return docs

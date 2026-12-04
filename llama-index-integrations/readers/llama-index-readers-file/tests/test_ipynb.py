from pathlib import Path

import nbformat
import pytest

from llama_index.readers.file import IPYNBReader


@pytest.mark.parametrize("concatenate", [False, True])
def test_ipynb_reader_keeps_unexecuted_code(tmp_path: Path, concatenate: bool) -> None:
    path = tmp_path / "unexecuted.ipynb"
    notebook = nbformat.v4.new_notebook(
        cells=[nbformat.v4.new_code_cell("print('hello')")],
        metadata={"language_info": {"name": "python"}},
    )
    nbformat.write(notebook, path)

    documents = IPYNBReader(concatenate=concatenate).load_data(
        path, extra_info={"source": "notebook"}
    )

    assert len(documents) == 1
    assert "print('hello')" in documents[0].text
    assert documents[0].metadata == {"source": "notebook"}


@pytest.mark.parametrize(
    "language_info",
    [{"name": "python", "nbconvert_exporter": "python"}, {"name": "julia"}, {}],
)
@pytest.mark.parametrize("concatenate", [False, True])
def test_ipynb_reader_uses_cell_boundaries(
    tmp_path: Path, language_info: dict, concatenate: bool
) -> None:
    path = tmp_path / "mixed.ipynb"
    notebook = nbformat.v4.new_notebook(
        cells=[
            nbformat.v4.new_markdown_cell("Introduction"),
            nbformat.v4.new_code_cell("print('executed')", execution_count=1),
            nbformat.v4.new_markdown_cell("Explanation"),
            nbformat.v4.new_code_cell("print('In[123]: is literal text')"),
        ],
        metadata={"language_info": language_info} if language_info else {},
    )
    nbformat.write(notebook, path)

    documents = IPYNBReader(concatenate=concatenate).load_data(path)

    expected = [
        "Introduction",
        "print('executed')",
        "Explanation",
        "print('In[123]: is literal text')",
    ]
    if concatenate:
        assert len(documents) == 1
        positions = [documents[0].text.index(text) for text in expected]
        assert positions == sorted(positions)
    else:
        assert len(documents) == len(expected)
        assert all(text in document.text for text, document in zip(expected, documents))
    assert all("#!/usr/bin/env" not in document.text for document in documents)


def test_ipynb_reader_converts_ipython_code(tmp_path: Path) -> None:
    path = tmp_path / "magic.ipynb"
    notebook = nbformat.v4.new_notebook(
        cells=[nbformat.v4.new_code_cell("%pwd", execution_count=1)],
        metadata={"language_info": {"name": "python", "nbconvert_exporter": "python"}},
    )
    nbformat.write(notebook, path)

    documents = IPYNBReader().load_data(path)

    assert len(documents) == 1
    assert "get_ipython().run_line_magic('pwd', '')" in documents[0].text
    assert "In[1]:" not in documents[0].text


@pytest.mark.parametrize("concatenate", [False, True])
@pytest.mark.parametrize(
    "cells",
    [
        [],
        [nbformat.v4.new_code_cell("")],
        [nbformat.v4.new_markdown_cell(" \n")],
        [nbformat.v4.new_raw_cell(" \n")],
    ],
)
def test_ipynb_reader_with_empty_notebook(
    tmp_path: Path, concatenate: bool, cells: list
) -> None:
    path = tmp_path / "empty.ipynb"
    nbformat.write(
        nbformat.v4.new_notebook(
            cells=cells,
            metadata={
                "language_info": {"name": "python", "nbconvert_exporter": "python"}
            },
        ),
        path,
    )

    documents = IPYNBReader(concatenate=concatenate).load_data(path)

    assert [document.text for document in documents] == ([""] if concatenate else [])


@pytest.mark.parametrize(
    "language_info", [{"name": "python", "nbconvert_exporter": "python"}, {}]
)
def test_ipynb_reader_respects_removed_source(
    tmp_path: Path, language_info: dict
) -> None:
    path = tmp_path / "removed.ipynb"
    metadata = {"transient": {"remove_source": True}}
    notebook = nbformat.v4.new_notebook(
        cells=[
            nbformat.v4.new_markdown_cell("hidden markdown", metadata=metadata),
            nbformat.v4.new_code_cell("hidden code", metadata=metadata),
            nbformat.v4.new_code_cell("print('visible')"),
        ],
        metadata={"language_info": language_info} if language_info else {},
    )
    nbformat.write(notebook, path)

    documents = IPYNBReader().load_data(path)

    assert len(documents) == 1
    assert "print('visible')" in documents[0].text
    assert "hidden" not in documents[0].text


def test_ipynb_reader_reads_from_fsspec(tmp_path: Path) -> None:
    from fsspec.implementations.memory import MemoryFileSystem

    fs = MemoryFileSystem()
    path = Path(f"/{tmp_path.name}/notebook.ipynb")
    notebook = nbformat.v4.new_notebook(
        cells=[nbformat.v4.new_code_cell("print('remote')")]
    )
    fs.pipe(str(path), nbformat.writes(notebook).encode())
    try:
        documents = IPYNBReader().load_data(path, extra_info={"remote": True}, fs=fs)
        assert len(documents) == 1
        assert "print('remote')" in documents[0].text
        assert documents[0].metadata == {"remote": True}
    finally:
        fs.rm(str(path))


@pytest.mark.parametrize(
    "language_info", [{"name": "python", "nbconvert_exporter": "python"}, {}]
)
@pytest.mark.parametrize("cell_type", ["markdown", "raw"])
def test_ipynb_reader_keeps_notebooks_without_code(
    tmp_path: Path, language_info: dict, cell_type: str
) -> None:
    path = tmp_path / "notes.ipynb"
    cell = (
        nbformat.v4.new_markdown_cell("Notebook notes")
        if cell_type == "markdown"
        else nbformat.v4.new_raw_cell("Notebook notes")
    )
    notebook = nbformat.v4.new_notebook(
        cells=[cell], metadata={"language_info": language_info} if language_info else {}
    )
    nbformat.write(notebook, path)

    documents = IPYNBReader().load_data(path)

    assert len(documents) == 1
    assert "Notebook notes" in documents[0].text


def test_ipynb_reader_loads_through_directory_reader(tmp_path: Path) -> None:
    from llama_index.core import SimpleDirectoryReader

    path = tmp_path / "notebook.ipynb"
    nbformat.write(
        nbformat.v4.new_notebook(
            cells=[nbformat.v4.new_code_cell("raise RuntimeError('not executed')")]
        ),
        path,
    )

    documents = SimpleDirectoryReader(
        input_files=[path], raise_on_error=True
    ).load_data()

    assert len(documents) == 1
    assert "raise RuntimeError('not executed')" in documents[0].text
    assert documents[0].metadata["file_name"] == path.name


def test_ipynb_reader_keeps_executed_code(tmp_path: Path) -> None:
    path = tmp_path / "executed.ipynb"
    nbformat.write(
        nbformat.v4.new_notebook(
            cells=[nbformat.v4.new_code_cell("print('control')", execution_count=7)],
            metadata={
                "language_info": {"name": "python", "nbconvert_exporter": "python"}
            },
        ),
        path,
    )

    documents = IPYNBReader().load_data(path)

    assert len(documents) == 1
    assert "print('control')" in documents[0].text

import asyncio
import importlib.util
import os
import tempfile
from pathlib import Path

import pytest
from fsspec.implementations.memory import MemoryFileSystem
from fsspec.implementations.dirfs import DirFileSystem
from llama_index.core import SimpleDirectoryReader
from llama_index.readers.file import HTMLTagReader


@pytest.fixture()
def html_str() -> str:
    return """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>HTML Sections Example</title>
</head>
<body>
    <header>
        <h1>Welcome to My Website</h1>
    </header>

    <nav>
        <ul>
            <li><a href="#">Home</a></li>
            <li><a href="#">About</a></li>
            <li><a href="#">Services</a></li>
            <li><a href="#">Contact</a></li>
        </ul>
    </nav>

    <section id="about">
        <h2>About Us</h2>
        <p>Lorem ipsum dolor sit amet, consectetur adipiscing elit.</p>
    </section>

    <section id="services">
        <h2>Our Services</h2>
        <ul>
            <li>Service 1</li>
            <li>Service 2</li>
            <li>Service 3</li>
        </ul>
    </section>

    <section>
        <h2>Contact Us</h2>
        <p>You can reach us at \
<a href="mailto:contact@example.com">contact@example.com</a>.</p>
    </section>

    <footer>
        <p>&copy; 2023 My Website</p>
    </footer>
</body>
</html>
"""


@pytest.mark.xfail(
    raises=ImportError,
    reason="Requires beautifulsoup4.",
    condition=importlib.util.find_spec("beautifulsoup4") is None,
)
def test_html_tag_reader(html_str: str) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w", delete=False, suffix=".html"
    ) as temp_file:
        temp_file.write(html_str)
        temp_file_path = Path(temp_file.name)

    reader = HTMLTagReader(ignore_no_id=True)
    docs = reader.load_data(temp_file_path)
    assert len(docs) == 2
    assert docs[0].metadata["tag_id"] == "about"
    assert docs[1].metadata["tag_id"] == "services"

    reader = HTMLTagReader()
    docs = reader.load_data(temp_file_path)
    assert len(docs) == 3
    assert docs[2].metadata["tag_id"] is None

    os.remove(temp_file.name)


def test_html_tag_reader_filesystem(tmp_path: Path) -> None:
    file = tmp_path / "remote.html"
    fs = MemoryFileSystem()
    fs.pipe(str(file), '<section id="intro">café</section>'.encode("utf-8"))
    try:
        docs = HTMLTagReader().load_data(file, fs=fs, extra_info={"source": "remote"})
        assert len(docs) == 1
        assert docs[0].text == "café"
        assert docs[0].metadata == {
            "tag": "section",
            "tag_id": "intro",
            "file_path": str(file),
            "source": "remote",
        }
    finally:
        fs.rm(str(file))


@pytest.mark.parametrize("directory_fs", [False, True])
@pytest.mark.parametrize("async_load", [False, True])
def test_html_directory_reader_filesystem(
    tmp_path: Path, directory_fs: bool, async_load: bool
) -> None:
    file = tmp_path / "remote.html"
    memory_fs = MemoryFileSystem()
    memory_fs.pipe(
        str(file),
        '<article id="intro">café</article><article>ignored</article>'.encode("utf-8"),
    )
    fs = DirFileSystem(path=str(tmp_path), fs=memory_fs) if directory_fs else memory_fs
    input_file = file.name if directory_fs else str(file)
    try:
        reader = SimpleDirectoryReader(
            input_files=[input_file],
            fs=fs,
            file_extractor={".html": HTMLTagReader(tag="article", ignore_no_id=True)},
            file_metadata=lambda _: {"source": "remote"},
            raise_on_error=True,
        )
        docs = asyncio.run(reader.aload_data()) if async_load else reader.load_data()
        assert len(docs) == 1
        assert docs[0].text == "café"
        assert docs[0].metadata == {
            "tag": "article",
            "tag_id": "intro",
            "file_path": input_file,
            "source": "remote",
        }
    finally:
        memory_fs.rm(str(file))


@pytest.mark.parametrize("string_path", [False, True])
def test_html_tag_reader_local_filesystem(tmp_path: Path, string_path: bool) -> None:
    file = tmp_path / "local.html"
    file.write_text('<section id="local">café</section>', encoding="utf-8")
    docs = HTMLTagReader().load_data(str(file) if string_path else file)
    assert len(docs) == 1
    assert docs[0].text == "café"
    assert docs[0].metadata == {
        "tag": "section",
        "tag_id": "local",
        "file_path": str(file),
    }

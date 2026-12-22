import pytest

from llama_index.core.node_parser.interface import TextSplitter
from llama_index.core.node_parser.text import SentenceSplitter, TokenTextSplitter
from llama_index.core.node_parser.text.utils import truncate_text


@pytest.mark.parametrize("splitter_cls", [TokenTextSplitter, SentenceSplitter])
@pytest.mark.parametrize("text", ["", " ", "\n\t", "   \n   "])
def test_truncate_blank_text(splitter_cls: type[TextSplitter], text: str) -> None:
    splitter = splitter_cls(chunk_size=16, chunk_overlap=0)
    assert truncate_text(text, splitter) == ""


@pytest.mark.parametrize("splitter_cls", [TokenTextSplitter, SentenceSplitter])
def test_truncate_nonempty_text(splitter_cls: type[TextSplitter]) -> None:
    splitter = splitter_cls(chunk_size=1, chunk_overlap=0)
    assert truncate_text("foo bar", splitter) == "foo"

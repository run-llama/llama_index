from typing import Callable, Dict, List, Tuple

import pytest

from llama_index.core.node_parser import (
    HTMLNodeParser,
    SimpleFileNodeParser,
)
from llama_index.core.node_parser.file.simple_file import FILE_NODE_PARSERS
from llama_index.core.schema import BaseNode, Document, TextNode


def test_unsupported_extension() -> None:
    simple_file_node_parser = SimpleFileNodeParser()

    nodes = simple_file_node_parser._parse_nodes(
        [
            Document(
                text="""def evenOdd(n):

  # if n&1 == 0, then num is even
  if n & 1:
    return False
  # if n&1 == 1, then num is odd
  else:
    return True"""
            )
        ]
    )
    assert len(nodes) == 1
    assert (
        nodes[0].text
        == "def evenOdd(n):\n\n  # if n&1 == 0, then num is even\n  if n & 1:\n    return False\n  # if n&1 == 1, then num is odd\n  else:\n    return True"
    )


def _make_recording_id_func() -> Tuple[
    List[Tuple[int, BaseNode]], Callable[[int, BaseNode], str]
]:
    calls: List[Tuple[int, BaseNode]] = []

    def custom_id(index: int, source: BaseNode) -> str:
        calls.append((index, source))
        return f"{source.id_}::{index}"

    return calls, custom_id


@pytest.mark.parametrize(
    ("text", "metadata"),
    [
        ("# Heading\nBody", {"extension": ".md"}),
        ("# Heading\nBody", {"file_path": "notes/readme.MD"}),
        ('{"key": "value"}', {"extension": ".json"}),
        ("plain text", {"extension": ".txt"}),
    ],
)
def test_custom_id_func(text: str, metadata: Dict[str, str]) -> None:
    calls, custom_id = _make_recording_id_func()

    document = Document(id_="source", text=text, metadata=metadata)
    nodes = SimpleFileNodeParser(id_func=custom_id).get_nodes_from_documents([document])

    assert len(nodes) == 1
    assert nodes[0].node_id == "source::0"
    assert calls == [(0, document)]


def test_custom_id_func_html(monkeypatch: pytest.MonkeyPatch) -> None:
    calls, custom_id = _make_recording_id_func()

    class RecordingHTMLParser(HTMLNodeParser):
        def get_nodes_from_node(self, node: BaseNode) -> List[TextNode]:
            return [self._build_node_from_split("Paragraph", node, {"tag": "p"})]

    monkeypatch.setitem(FILE_NODE_PARSERS, ".html", RecordingHTMLParser)
    document = Document(
        id_="source", text="<p>Paragraph</p>", metadata={"extension": ".html"}
    )
    nodes = SimpleFileNodeParser(id_func=custom_id).get_nodes_from_documents([document])

    assert len(nodes) == 1
    assert nodes[0].node_id == "source::0"
    assert calls == [(0, document)]

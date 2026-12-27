from llama_index.core.node_parser.text.sentence_window import (
    SentenceWindowNodeParser,
)
from llama_index.core.schema import Document


def test_split_and_window() -> None:
    document = Document(text="This is a test 1. This is a test 2. This is a test 3.")

    node_parser = SentenceWindowNodeParser.from_defaults()

    nodes = node_parser.get_nodes_from_documents([document])

    assert len(nodes) == 3
    assert nodes[0].get_content() == "This is a test 1. "
    assert nodes[1].get_content() == "This is a test 2. "
    assert nodes[2].get_content() == "This is a test 3."

    assert (
        nodes[0].metadata["window"]
        == "This is a test 1.  This is a test 2.  This is a test 3."
    )
    assert nodes[0].metadata["original_text"] == "This is a test 1. "


def test_next_node_uses_final_metadata_and_hash() -> None:
    document = Document(
        text="First sentence. Second sentence.", metadata={"source_file": "manual.txt"}
    )
    parser = SentenceWindowNodeParser.from_defaults(
        window_size=1,
        sentence_splitter=lambda text: ["First sentence. ", "Second sentence."],
    )

    first, second = parser.get_nodes_from_documents([document])

    assert first.next_node is not None
    assert first.next_node.metadata == second.metadata
    assert first.next_node.hash == second.hash

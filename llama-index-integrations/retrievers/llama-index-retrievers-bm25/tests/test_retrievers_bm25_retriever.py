import os
import shutil

from llama_index.core import Document
from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.retrievers.bm25.base import BM25Retriever
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.vector_stores.types import (
    MetadataFilters,
    MetadataFilter,
    FilterOperator,
)


def test_class():
    names_of_base_classes = [b.__name__ for b in BM25Retriever.__mro__]
    assert BaseRetriever.__name__ in names_of_base_classes


def test_scores():
    documents = [
        Document(text="Large Language Model"),
        Document(text="LlamaIndex is a data framework for your LLM application"),
        Document(text="How to use LlamaIndex"),
    ]

    splitter = SentenceSplitter(chunk_size=1024)
    nodes = splitter.get_nodes_from_documents(documents)

    retriever = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=2)
    result_nodes = retriever.retrieve("llamaindex llm")
    assert len(result_nodes) == 2
    for node in result_nodes:
        assert node.score is not None
        assert node.score > 0.0


def test_cjk_bigram_tokenization_preserves_english_search():
    documents = [
        Document(text="床前明月光疑是地上霜举头望明月低头思故乡"),
        Document(text="春眠不觉晓处处闻啼鸟夜来风雨声花落知多少"),
        Document(text="The quick brown fox jumps over the lazy dog"),
    ]
    retriever = BM25Retriever.from_defaults(
        nodes=documents, similarity_top_k=3, cjk_bigram=True
    )

    chinese_results = retriever.retrieve("故乡")
    assert chinese_results[0].node.get_content() == documents[0].text
    assert chinese_results[0].score is not None
    assert chinese_results[0].score > 0.0

    english_results = retriever.retrieve("quick fox")
    assert english_results[0].node.get_content() == documents[2].text


def test_cjk_bigram_options_are_persisted(tmp_path):
    documents = [
        Document(text="床前明月光疑是地上霜举头望明月低头思故乡"),
        Document(text="春眠不觉晓处处闻啼鸟夜来风雨声花落知多少"),
    ]
    retriever = BM25Retriever.from_defaults(
        nodes=documents,
        similarity_top_k=2,
        token_pattern=r"(?u)\b\w+\b",
        cjk_bigram=True,
    )
    retriever.persist(str(tmp_path))

    loaded = BM25Retriever.from_persist_dir(str(tmp_path))

    assert loaded.cjk_bigram is True
    assert loaded.token_pattern == r"(?u)\b\w+\b"
    assert loaded.retrieve("故乡")[0].node.get_content() == documents[0].text


def test_cjk_bigram_preserves_mixed_script_boundaries():
    documents = [
        Document(text="Python数据分析入门"),
        Document(text="JavaScript网页开发"),
    ]
    retriever = BM25Retriever.from_defaults(
        nodes=documents, similarity_top_k=2, cjk_bigram=True
    )
    for query in ("Python", "数据", "Python数据"):
        result = retriever.retrieve(query)[0]
        assert result.node.get_content() == documents[0].text
        assert result.score is not None and result.score > 0



def test_cjk_single_character_queries_match_inside_runs(tmp_path):
    documents = [
        Document(text="床前明月光疑是地上霜"),
        Document(text="春眠不觉晓处处闻啼鸟"),
        Document(text="The quick brown fox"),
    ]
    retriever = BM25Retriever.from_defaults(
        nodes=documents, similarity_top_k=3, cjk_bigram=True
    )
    retriever.persist(str(tmp_path))
    loaded = BM25Retriever.from_persist_dir(str(tmp_path))

    for instance in (retriever, loaded):
        result = instance.retrieve("月")[0]
        assert result.node.get_content() == documents[0].text
        assert result.score is not None and result.score > 0
        assert instance.retrieve("quick fox")[0].node.get_content() == documents[2].text


def test_cjk_custom_token_pattern_is_preserved():
    pattern = r"(?u)\b\w\w\w+\b"
    retriever = BM25Retriever.from_defaults(
        nodes=[Document(text="Python 数据分析"), Document(text="JavaScript 网页开发")],
        similarity_top_k=2,
        token_pattern=pattern,
        cjk_bigram=True,
    )
    assert retriever.token_pattern == pattern
    assert retriever._effective_token_pattern == pattern


def test_large_value_of_top_k():
    documents = [Document.example()]

    splitter = SentenceSplitter(chunk_size=1024)
    nodes = splitter.get_nodes_from_documents(documents)

    # Passing a high value of similarity_top_k w.r.t Document example
    similarity_top_k = 20
    retriever = BM25Retriever.from_defaults(
        nodes=nodes, similarity_top_k=similarity_top_k
    )
    result_nodes = retriever.retrieve("What is llama index about?")

    # As we had less nodes then similarity_top_k in the retriever
    assert len(result_nodes) < similarity_top_k
    # Retrieved nodes should be all the nodes added in retriever
    assert len(result_nodes) == len(nodes)


def test_metadata_filtering():
    # https://rachellegardner.com/the-one-sentence-summary/
    documents = [
        Document(
            text="A boy wizard begins training and must battle for his life with the Dark Lord who murdered his parents",
            metadata={
                "book": "Harry Potter And The Sorcerer's Stone",
                "author": "J.K. Rowling",
            },
        ),
        Document(
            text="In the south in the 1960s, three women cross racial boundaries to begin a movement that will forever change their town and the way women view one another.",
            metadata={"book": "The Help", "author": "Kathryn Stockett"},
        ),
        Document(
            text="Chaos is unleashed on a quiet coastal town when an unassuming crippled woman raises a young boy from the dead, unlocking a centuries-old curse.",
            metadata={"book": "When Faith Awakes", "author": "Mike Duran"},
        ),
        Document(
            text="Identity theft becomes fatal for a patient and puts a young doctor's reputation and medical practice in jeopardy",
            metadata={"book": "Medical Error", "author": "Richard Mabry"},
        ),
        Document(
            text="Harry returns to Hogwarts and uncovers the mystery behind a hidden chamber and a monster that is petrifying students, ultimately discovering that Tom Riddle—Voldemort's younger self—was behind it all.",
            metadata={
                "book": "Harry Potter and the Chamber of Secrets",
                "author": "J.K. Rowling",
            },
        ),
    ]

    splitter = SentenceSplitter(chunk_size=1024)
    nodes = splitter.get_nodes_from_documents(documents)

    similarity_top_k = 5
    without_filter_retriever = BM25Retriever.from_defaults(
        nodes=nodes, similarity_top_k=similarity_top_k
    )
    result_nodes = without_filter_retriever.retrieve(
        "Tell me about Harry potter books?"
    )
    # Only fetch those documents with score greater than 0
    relevant_nodes = _count_score_greater_than_zero(result_nodes)
    # As 5 documents it fetch all documents
    assert relevant_nodes == 5

    with_filter_retriever = BM25Retriever.from_defaults(
        nodes=nodes,
        similarity_top_k=similarity_top_k,
        filters=MetadataFilters(
            filters=[
                MetadataFilter(
                    key="author", operator=FilterOperator.EQ, value="J.K. Rowling"
                )
            ]
        ),
    )
    result_nodes = with_filter_retriever.retrieve("Tell me about Harry potter books?")
    # Only fetch those documents with score greater than 0
    relevant_nodes = _count_score_greater_than_zero(result_nodes)
    # It will fetch only filtered by metadata documents and others will be 0
    assert relevant_nodes == 2


def _count_score_greater_than_zero(nodes):
    count = 0
    for node in nodes:
        print(node.score)
        count = count + (node.score > 0)
    return count


def test_persist_and_load():
    documents = [Document.example()]

    splitter = SentenceSplitter(chunk_size=1024)
    nodes = splitter.get_nodes_from_documents(documents)

    # Passing a high value of similarity_top_k w.r.t Document example
    similarity_top_k = 20
    retriever = BM25Retriever.from_defaults(
        nodes=nodes, similarity_top_k=similarity_top_k
    )

    # Persist the retriever
    try:
        retriever.persist("test_retriever")

        # Load the retriever
        _ = BM25Retriever.from_persist_dir("test_retriever")
    finally:
        # Clean up the test_retriever directory
        if os.path.exists("test_retriever"):
            shutil.rmtree("test_retriever")

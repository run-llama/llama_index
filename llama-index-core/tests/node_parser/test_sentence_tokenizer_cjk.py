from llama_index.core.node_parser import SentenceWindowNodeParser
from llama_index.core.node_parser.text.utils import split_by_sentence_tokenizer
from llama_index.core.schema import Document


def test_chinese_sentences_split_without_spaces() -> None:
    split = split_by_sentence_tokenizer()
    text = "第一句讲机器学习。第二句讲深度学习！第三句讲大模型？第四句是总结。"
    assert split(text) == [
        "第一句讲机器学习。",
        "第二句讲深度学习！",
        "第三句讲大模型？",
        "第四句是总结。",
    ]


def test_japanese_sentences_split_without_spaces() -> None:
    split = split_by_sentence_tokenizer()
    text = "これは一文目です。これは二文目です！三文目ですか？"
    assert split(text) == [
        "これは一文目です。",
        "これは二文目です！",
        "三文目ですか？",
    ]


def test_english_sentences_unchanged() -> None:
    split = split_by_sentence_tokenizer()
    text = "First sentence here. Second sentence! Third one? Done."
    assert split(text) == [
        "First sentence here. ",
        "Second sentence! ",
        "Third one? ",
        "Done.",
    ]


def test_mixed_chinese_english_text() -> None:
    split = split_by_sentence_tokenizer()
    text = "机器学习很重要。Machine learning is important. 深度学习也一样！"
    assert split(text) == [
        "机器学习很重要。",
        "Machine learning is important. ",
        "深度学习也一样！",
    ]


def test_cjk_terminator_with_closing_quote() -> None:
    split = split_by_sentence_tokenizer()
    text = "他说：「好。」然后离开了。"
    assert split(text) == ["他说：「好。」", "然后离开了。"]


def test_sentence_window_chinese() -> None:
    document = Document(
        text="第一句讲机器学习。第二句讲深度学习！第三句讲大模型？第四句是总结。"
    )
    node_parser = SentenceWindowNodeParser.from_defaults(window_size=1)
    nodes = node_parser.get_nodes_from_documents([document])
    assert len(nodes) == 4
    assert nodes[0].get_content() == "第一句讲机器学习。"
    assert "第二句讲深度学习！" in nodes[0].metadata["window"]


def test_half_width_terminators_before_cjk() -> None:
    split = split_by_sentence_tokenizer()
    assert split("这很重要!下一句开始了?是的.") == ["这很重要!", "下一句开始了?", "是的."]
    # English abbreviations/decimals are not split by the half-width rule.
    assert "3.14" in split("Pi is 3.14 here. Done.")[-2]
    # Half-width terminator before a closing quote still splits.
    assert split("他说：「好!」然后离开了。") == ["他说：「好!」", "然后离开了。"]


def test_sentence_splitter_cjk_chunking() -> None:
    from llama_index.core.node_parser import SentenceSplitter

    text = "第一句讲机器学习。第二句讲深度学习！第三句讲大模型？第四句是总结。"
    splitter = SentenceSplitter(chunk_size=20, chunk_overlap=0)
    chunks = splitter.split_text(text)
    assert "".join(chunks) == text
    assert all(chunk.endswith(("。", "！", "？")) for chunk in chunks)


def test_cjk_trailing_newline_absorbed() -> None:
    split = split_by_sentence_tokenizer()
    assert split("今天天氣很好。我們去公園散步吧。\n") == [
        "今天天氣很好。",
        "我們去公園散步吧。\n",
    ]


def test_cjk_newline_between_sentences_absorbed() -> None:
    split = split_by_sentence_tokenizer()
    assert split("今天天氣很好。\n我們去公園散步吧。") == [
        "今天天氣很好。\n",
        "我們去公園散步吧。",
    ]

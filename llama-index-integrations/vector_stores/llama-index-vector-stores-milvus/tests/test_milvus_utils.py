from llama_index.vector_stores.milvus.utils import parse_filter_value


def test_parse_filter_value_text_match_escapes_like_wildcards():
    assert parse_filter_value("hello", is_text_match=True) == "'hello%'"
    assert parse_filter_value("100%_off", is_text_match=True) == "'100\\\\%\\\\_off%'"
    assert parse_filter_value("a\\b'c", is_text_match=True) == "'a\\\\b\\'c%'"

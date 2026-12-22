from llama_index.core.utils import resolve_binary


def test_resolve_binary_data_url_percent_decoded_and_special_chars() -> None:
    assert resolve_binary(url="data:text/plain,hello%20world").getvalue() == b"hello world"
    assert (
        resolve_binary(url="data:text/plain,hello?query=1#frag").getvalue()
        == b"hello?query=1#frag"
    )
    assert (
        resolve_binary(url="data:text/plain;BASE64,aGVsbG8=").getvalue() == b"hello"
    )

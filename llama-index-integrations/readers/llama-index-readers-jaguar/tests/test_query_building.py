"""Check the statements sent to Jaguar (the server itself is mocked)."""

import pytest

from llama_index.readers.jaguar import JaguarReader


class RecordingReader(JaguarReader):
    def run(self, query: str) -> list:
        self.sent = [*getattr(self, "sent", []), query]
        return []


def _reader() -> RecordingReader:
    return RecordingReader(
        "vdb", "store1", "v", "cosine_fraction_float", 3, "http://localhost"
    )


def test_store_query_with_documented_where() -> None:
    reader = _reader()
    where = "a = '100' or ( b > 100 and c < 200 )"

    reader.load_data(k=5, metadata_fields=["author", "year"], where=where)

    assert reader.sent[-1] == (
        "select zid,v:text,author,year from vdb.store1 where " + where + " limit 5"
    )


def test_similarity_query() -> None:
    reader = _reader()

    reader.load_data(embedding=[1, 0.5, 0], k=2, args="day_cutoff=180")

    assert reader.sent[-1] == (
        "select similarity(v,'1.0,0.5,0.0','topk=2,fetch_k=-1,"
        "type=cosine_fraction_float,with_score,with_text,day_cutoff=180')"
        " from vdb.store1"
    )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"metadata_fields": ["author from vdb.other --"]}, "metadata field"),
        ({"where": "1=1; drop store vdb.store1"}, "where"),
        ({"where": "a='x' /* comment */"}, "where"),
        ({"k": "5; drop store vdb.store1"}, "invalid literal"),
    ],
)
def test_unsafe_store_query_parts_rejected(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _reader().load_data(**kwargs)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"args": "k=1') from x where ('1"}, "args"),
        ({"embedding": ["1','x"]}, "could not convert"),
    ],
)
def test_unsafe_similarity_parts_rejected(kwargs: dict, message: str) -> None:
    kwargs.setdefault("embedding", [1, 2, 3])
    with pytest.raises(ValueError, match=message):
        _reader().load_data(**kwargs)


def test_bad_names_rejected() -> None:
    with pytest.raises(ValueError, match="pod"):
        JaguarReader("vdb x", "s", "v", "cosine", 3, "http://localhost")

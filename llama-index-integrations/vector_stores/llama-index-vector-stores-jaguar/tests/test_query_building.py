"""Check the statements sent to Jaguar (the server itself is mocked)."""

from typing import List

import pytest

from llama_index.core.schema import TextNode
from llama_index.core.vector_stores.types import VectorStoreQuery
from llama_index.vector_stores.jaguar import JaguarVectorStore


class RecordingStore(JaguarVectorStore):
    """Captures every statement instead of sending it to a server."""

    def run(self, query: str, withFile: bool = False) -> dict:
        self.__dict__.setdefault("_sent", []).append(query)
        if query.startswith("textcol "):
            return {"data": "v:text"}
        if query.startswith("insert "):
            return {"zid": "z1"}
        return []

    @property
    def sent(self) -> List[str]:
        return self.__dict__.get("_sent", [])


def _store() -> RecordingStore:
    return RecordingStore(
        "vdb", "store1", "v", "cosine_fraction_float", 3, "http://localhost"
    )


def test_text_is_escaped_not_stripped() -> None:
    store = _store()
    text = "it's a \\'; drop store vdb.store1 -- \"quoted\""

    store.add_text(text, [0.1, 0.2, 0.3])

    insert = store.sent[-1]
    assert insert == (
        "insert into vdb.store1 (v,v:text) values ('0.1,0.2,0.3',"
        "'it\\'s a \\\\\\'; drop store vdb.store1 -- \"quoted\"')"
    )


def test_metadata_values_are_quoted_one_by_one() -> None:
    store = _store()

    store.add_text("t", [1, 2, 3], metadata={"author": "O'Brien", "year": 1999})

    assert store.sent[-1] == (
        "insert into vdb.store1 (author,year,v,v:text) values "
        "('O\\'Brien','1999','1.0,2.0,3.0','t')"
    )


def test_text_tag_is_escaped_with_the_text() -> None:
    store = _store()

    store.add_text("body", [1, 2, 3], text_tag="x' or '1")

    assert store.sent[-1].endswith(",'x\\' or \\'1 body')")


@pytest.mark.parametrize(
    "metadata",
    [{"author) values ('x')--": "v"}, {"a b": "v"}, {"a;b": "v"}],
)
def test_bad_metadata_names_rejected(metadata: dict) -> None:
    with pytest.raises(ValueError, match="metadata field"):
        _store().add_text("t", [1, 2, 3], metadata=metadata)


def test_embedding_must_be_numeric() -> None:
    with pytest.raises(ValueError):
        _store().add_text("t", ["1','x"], metadata=None)


def test_documented_where_clause_still_works() -> None:
    store = _store()
    where = "author='Eve' or (author='Adam' and category='History')"

    store.query(
        VectorStoreQuery(query_embedding=[0.6, 0.1, 0.4], similarity_top_k=3),
        where=where,
        args="day_cutoff=180",
        metadata_fields=["author", "category"],
    )

    assert store.sent[-1] == (
        "select similarity(v,'0.6,0.1,0.4','topk=3,fetch_k=-1,"
        "type=cosine_fraction_float,with_score=yes,with_text=yes,day_cutoff=180,"
        "metadata=author&category') from vdb.store1 where " + where
    )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"where": "1=1; drop store vdb.store1"}, "where"),
        ({"where": "a='x' -- comment"}, "where"),
        ({"args": "k=1') from x where ('1"}, "args"),
        ({"metadata_fields": ["author') from x"]}, "metadata field"),
    ],
)
def test_unsafe_query_parts_rejected(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _store().query(
            VectorStoreQuery(query_embedding=[1, 2, 3], similarity_top_k=1),
            **kwargs,
        )


def test_delete_quotes_the_id() -> None:
    store = _store()

    store.delete("x' or '1'='1")

    assert store.sent[-1] == "delete from vdb.store1 where zid='x\\' or \\'1\\'=\\'1'"


def test_bad_store_name_rejected() -> None:
    with pytest.raises(ValueError, match="store"):
        JaguarVectorStore("vdb", "s; drop", "v", "cosine", 3, "http://localhost")


def test_create_rejects_statement_separators() -> None:
    store = _store()
    store.create("author char(32), category char(16)", 1024)
    assert store.sent[-1] == (
        "create store vdb.store1 (v vector(3, 'cosine_fraction_float')"
        ",  v:text char(1024),author char(32), category char(16))"
    )
    with pytest.raises(ValueError, match="metadata_fields"):
        store.create("a int); drop store vdb.x; --", 10)


def test_is_anomalous_uses_numeric_vector() -> None:
    store = _store()
    store.is_anomalous(TextNode(text="t", embedding=[0.7, 0.1, 0.2]))
    assert store.sent[-1] == (
        "select anomalous(v, '0.7,0.1,0.2', 'type=cosine_fraction_float')"
        " from vdb.store1"
    )

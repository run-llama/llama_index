import os
import tempfile

from llama_index.core.graph_stores.simple import SimpleGraphStore, SimpleGraphStoreData


def test_delete_single_triplet_preserves_remaining() -> None:
    store = SimpleGraphStore()
    store.upsert_triplet("alice", "likes", "tea")
    store.upsert_triplet("alice", "likes", "coffee")

    store.delete("alice", "likes", "tea")

    assert store.get("alice") == [["likes", "coffee"]]


def test_delete_last_triplet_removes_subject_key() -> None:
    store = SimpleGraphStore()
    store.upsert_triplet("alice", "likes", "tea")

    store.delete("alice", "likes", "tea")

    assert store.get("alice") == []
    assert "alice" not in store.to_dict()["graph_dict"]


def test_delete_nonexistent_triplet_or_subject_is_noop() -> None:
    store = SimpleGraphStore()
    store.upsert_triplet("alice", "likes", "tea")

    store.delete("alice", "likes", "water")
    store.delete("bob", "likes", "tea")

    assert store.get("alice") == [["likes", "tea"]]


def test_delete_after_persist_round_trip() -> None:
    store = SimpleGraphStore()
    store.upsert_triplet("alice", "likes", "tea")
    store.upsert_triplet("alice", "likes", "coffee")

    with tempfile.TemporaryDirectory() as tmpdir:
        persist_path = os.path.join(tmpdir, "simple_graph.json")
        store.persist(persist_path)
        loaded = SimpleGraphStore.from_persist_path(persist_path)

    loaded.delete("alice", "likes", "tea")
    assert loaded.get("alice") == [["likes", "coffee"]]


def test_delete_legacy_tuple_entry() -> None:
    data = SimpleGraphStoreData(graph_dict={"alice": [("likes", "tea")]})  # type: ignore[list-item]
    store = SimpleGraphStore(data=data)

    store.delete("alice", "likes", "tea")

    assert store.get("alice") == []
    assert "alice" not in store.to_dict()["graph_dict"]

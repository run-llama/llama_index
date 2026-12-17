import pickle
from pathlib import Path

import pytest

from llama_index.core.schema import TextNode
from llama_index.vector_stores.txtai import TxtaiVectorStore

txtai = pytest.importorskip("txtai")


def _store() -> TxtaiVectorStore:
    store = TxtaiVectorStore(txtai.ann.ANNFactory.create({"backend": "numpy"}))
    store.add([TextNode(text="hello", embedding=[1.0, 0.0, 0.0])])
    return store


def test_persist_writes_json_config_only(tmp_path: Path) -> None:
    persist_path = str(tmp_path / "vector_store.json")
    _store().persist(persist_path)

    assert (tmp_path / "config.json").exists()
    assert not (tmp_path / "config").exists()

    loaded = TxtaiVectorStore.from_persist_path(persist_path)
    assert loaded.client.config["backend"] == "numpy"


def test_legacy_pickle_config_refused_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ALLOW_PICKLE", raising=False)
    persist_path = str(tmp_path / "vector_store.json")
    store = _store()
    store.persist(persist_path)
    # Simulate a store written by an older version.
    (tmp_path / "config.json").unlink()
    with open(tmp_path / "config", "wb") as f:
        pickle.dump(store.client.config, f)

    with pytest.raises(ValueError, match="allow_pickle=True"):
        TxtaiVectorStore.from_persist_path(persist_path)

    loaded = TxtaiVectorStore.from_persist_path(persist_path, allow_pickle=True)
    assert loaded.client.config["backend"] == "numpy"

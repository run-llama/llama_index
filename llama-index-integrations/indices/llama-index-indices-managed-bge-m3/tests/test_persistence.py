import pickle
from pathlib import Path

import numpy as np
import pytest

from llama_index.indices.managed.bge_m3.base import (
    BGEM3Index,
    EMBEDDINGS_FNAME,
    LEGACY_PICKLE_FNAME,
    _load_multi_embed_store,
    _save_multi_embed_store,
)


def _fake_store():
    return {
        "dense_vecs": np.random.rand(2, 4).astype(np.float16),
        "lexical_weights": [
            {"101": np.float32(0.25), "7": np.float32(0.5)},
            {"42": np.float32(1.0)},
        ],
        # One multi-vector per document, with a different number of rows each.
        "colbert_vecs": [
            np.random.rand(3, 4).astype(np.float32),
            np.random.rand(5, 4).astype(np.float32),
        ],
    }


def test_multi_embed_store_round_trip(tmp_path: Path) -> None:
    store = _fake_store()
    _save_multi_embed_store(tmp_path, store)

    loaded = _load_multi_embed_store(tmp_path)

    np.testing.assert_array_equal(loaded["dense_vecs"], store["dense_vecs"])
    assert loaded["dense_vecs"].dtype == np.float16
    assert loaded["lexical_weights"] == [{"101": 0.25, "7": 0.5}, {"42": 1.0}]
    assert len(loaded["colbert_vecs"]) == 2
    for got, expected in zip(loaded["colbert_vecs"], store["colbert_vecs"]):
        np.testing.assert_array_equal(got, expected)


def test_saved_files_do_not_need_pickle(tmp_path: Path) -> None:
    _save_multi_embed_store(tmp_path, _fake_store())

    assert not (tmp_path / LEGACY_PICKLE_FNAME).exists()
    # Would raise if any array had been stored as a pickled object.
    with np.load(tmp_path / EMBEDDINGS_FNAME, allow_pickle=False) as data:
        for key in data.files:
            data[key]


def test_legacy_pickle_refused_by_default(tmp_path: Path) -> None:
    with open(tmp_path / LEGACY_PICKLE_FNAME, "wb") as f:
        pickle.dump({"dense_vecs": np.zeros((1, 2))}, f)

    with pytest.raises(ValueError, match="allow_pickle=True"):
        BGEM3Index.load_from_disk(str(tmp_path))


def test_missing_embeddings_raise(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        BGEM3Index.load_from_disk(str(tmp_path))

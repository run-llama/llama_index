from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from threading import Barrier

from fsspec.implementations.local import LocalFileSystem
import pytest

from llama_index.core.data_structs.data_structs import IndexDict
from llama_index.core.graph_stores.simple import SimpleGraphStore
from llama_index.core.objects.base_node_mapping import SimpleObjectNodeMapping
from llama_index.core.schema import TextNode
from llama_index.core.storage.kvstore.simple_kvstore import SimpleKVStore
from llama_index.core.storage.storage_context import StorageContext
from llama_index.core.vector_stores.simple import SimpleVectorStore


def test_storage_context_dict() -> None:
    storage_context = StorageContext.from_defaults()

    # add
    node = TextNode(text="test", embedding=[0.0, 0.0, 0.0])
    index_struct = IndexDict()
    storage_context.vector_store.add([node])
    storage_context.docstore.add_documents([node])
    storage_context.index_store.add_index_struct(index_struct)
    # Refetch the node from the storage context,
    # as its metadata and hash may have changed.
    retrieved_node = storage_context.docstore.get_document(node.node_id)

    # save
    save_dict = storage_context.to_dict()

    # load
    loaded_storage_context = StorageContext.from_dict(save_dict)

    # test
    assert loaded_storage_context.docstore.get_node(node.node_id) == retrieved_node
    assert (
        storage_context.index_store.get_index_struct(index_struct.index_id)
        == index_struct
    )


@pytest.mark.parametrize("store_kind", ["kv", "graph", "vector"])
def test_fsspec_stores_tolerate_concurrent_directory_creation(
    tmp_path: Path, store_kind: str
) -> None:
    directory = tmp_path / f"concurrent-{store_kind}"
    writers_ready = Barrier(2, timeout=5)

    class SynchronizedLocalFileSystem(LocalFileSystem):
        def exists(self, path: str) -> bool:
            exists = super().exists(path)
            if path == str(directory):
                writers_ready.wait()
            return exists

    fs = SynchronizedLocalFileSystem()
    paths = [str(directory / f"{index}.json") for index in range(2)]

    def persist_one(index: int) -> None:
        if store_kind == "kv":
            store = SimpleKVStore()
            store.put("key", {"value": index})
            store.persist(paths[index], fs=fs)
        elif store_kind == "graph":
            store = SimpleGraphStore()
            store.upsert_triplet(f"s{index}", "rel", f"o{index}")
            store.persist(paths[index], fs=fs)
        else:
            store = SimpleVectorStore()
            store.add([TextNode(id_=f"n{index}", text=f"t{index}", embedding=[1.0])])
            store.persist(paths[index], fs=fs)

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(persist_one, index) for index in range(2)]
        for future in futures:
            future.result()

    for index, path in enumerate(paths):
        if store_kind == "kv":
            assert SimpleKVStore.from_persist_path(path, fs=fs).get("key") == {
                "value": index
            }
        elif store_kind == "graph":
            assert SimpleGraphStore.from_persist_path(path, fs=fs).get(f"s{index}") == [
                ["rel", f"o{index}"]
            ]
        else:
            assert SimpleVectorStore.from_persist_path(path, fs=fs).get(
                f"n{index}"
            ) == [1.0]


def test_object_node_mapping_tolerates_concurrent_directory_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = tmp_path / "concurrent-object-mapping"
    writers_ready = Barrier(2, timeout=5)
    real_exists = os.path.exists

    def synchronized_exists(path: str) -> bool:
        exists = real_exists(path)
        if path == str(directory):
            writers_ready.wait()
        return exists

    monkeypatch.setattr(os.path, "exists", synchronized_exists)
    fnames = ["mapping_0.pkl", "mapping_1.pkl"]

    def persist_one(index: int) -> None:
        mapping = SimpleObjectNodeMapping.from_objects([f"obj-{index}"])
        mapping.persist(str(directory), obj_node_mapping_fname=fnames[index])

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(persist_one, index) for index in range(2)]
        for future in futures:
            future.result()

    for index, fname in enumerate(fnames):
        restored = SimpleObjectNodeMapping.from_persist_dir(
            str(directory), obj_node_mapping_fname=fname
        )
        assert f"obj-{index}" in restored.obj_node_mapping.values()

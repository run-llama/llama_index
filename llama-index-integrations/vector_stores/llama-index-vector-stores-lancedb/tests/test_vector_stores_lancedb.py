from typing import Any
from llama_index.core.vector_stores.types import BasePydanticVectorStore
from llama_index.vector_stores.lancedb import LanceDBVectorStore
from llama_index.core import VectorStoreIndex
from llama_index.vector_stores.lancedb.base import (
    TableNotFoundError,
    VectorStoreQuery,
    _to_lance_filter,
)
import pytest
import pytest
from llama_index.core import VectorStoreIndex
from llama_index.core.schema import NodeRelationship, RelatedNodeInfo, TextNode
from llama_index.vector_stores.lancedb import LanceDBVectorStore
from llama_index.core.embeddings.mock_embed_model import MockEmbedding
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.settings import Settings
from pathlib import Path
from llama_index.core.vector_stores.types import (
    MetadataFilters,
    MetadataFilter,
    FilterOperator,
)

try:
    from lancedb.pydantic import Vector, LanceModel
    import lancedb

    deps = True
except ImportError:
    deps = None


class TestModel(LanceModel):
    text: str
    id_: str
    vector: Vector(dim=3)


class TmpMockEmbedding(MockEmbedding):
    async def _aget_text_embedding(self, text: str) -> list[float]:
        if text == "test1":
            return [0.1, 0.2, 0.3]
        elif text == "test2":
            return [0.4, 0.5, 0.7]
        elif text == "test3":
            return [0.6, 0.2, 0.1]
        return self._get_vector()

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return await self._aget_text_embedding(text=query)

    def _get_query_embedding(self, query: str) -> list[float]:
        """Get query embedding."""
        return self._get_text_embedding(text=query)

    def _get_text_embedding(self, text: str) -> list[float]:
        """Get text embedding."""
        if text == "test1":
            return [0.1, 0.2, 0.3]
        elif text == "test2":
            return [0.4, 0.5, 0.6]
        elif text == "test3":
            return [0.6, 0.2, 0.1]
        return self._get_vector()


@pytest.fixture(scope="module")
def embed_model() -> BaseEmbedding:
    embed_model = TmpMockEmbedding(embed_dim=3)
    embed_model.callback_manager = Settings.callback_manager
    return embed_model


@pytest.fixture(scope="module")
def text_node_list(embed_model) -> list[TextNode]:
    nodes = [
        TextNode(
            text="test1",
            id_="11111111-1111-1111-1111-111111111111",
            relationships={NodeRelationship.SOURCE: RelatedNodeInfo(node_id="test-0")},
        ),
        TextNode(
            text="test2",
            id_="22222222-2222-2222-2222-222222222222",
            relationships={NodeRelationship.SOURCE: RelatedNodeInfo(node_id="test-1")},
        ),
        TextNode(
            text="test3",
            id_="33333333-3333-3333-3333-333333333333",
            relationships={NodeRelationship.SOURCE: RelatedNodeInfo(node_id="test-2")},
        ),
    ]

    for node in nodes:
        node_embedding = embed_model.get_text_embedding(node.text)
        node.embedding = node_embedding
    return nodes


def test_class():
    names_of_base_classes = [b.__name__ for b in LanceDBVectorStore.__mro__]
    assert BasePydanticVectorStore.__name__ in names_of_base_classes


@pytest.mark.skipif(
    deps is None,
    reason="Need to install lancedb locally to run this test.",
)
@pytest.mark.parametrize("mode", ["overwrite", "create"])
def test_vector_store_init_create_pass(tmp_path: Path, mode: str) -> None:
    # given
    # when
    vector_store = LanceDBVectorStore(uri=str(tmp_path / "test_lancedb"), mode=mode)

    # then
    assert vector_store._table is None
    with pytest.raises(TableNotFoundError):
        vector_store.table


@pytest.mark.skipif(
    deps is None,
    reason="Need to install lancedb locally to run this test.",
)
@pytest.mark.parametrize("mode", ["overwrite", "create", "append"])
def test_vector_store_init_table_exists(tmp_path: Path, mode: str) -> None:
    # given
    connection = lancedb.connect(str(tmp_path / "test_lancedb"))
    connection.create_table(name="test_table", schema=TestModel)

    # when
    vector_store = LanceDBVectorStore(
        mode=mode, table_name="test_table", connection=connection
    )

    # then
    assert isinstance(vector_store._table, lancedb.db.LanceTable)
    assert isinstance(vector_store.table, lancedb.db.LanceTable)


@pytest.mark.skipif(
    deps is None,
    reason="Need to install lancedb locally to run this test.",
)
def test_vector_store_init_append_error(tmp_path: Path) -> None:
    # given
    connection = lancedb.connect(str(tmp_path / "test_lancedb"))

    # when & then
    with pytest.raises(TableNotFoundError):
        LanceDBVectorStore(
            mode="append", table_name="test_table", connection=connection
        )


@pytest.mark.skipif(
    deps is None,
    reason="Need to install lancedb locally to run this test.",
)
def test_vector_store_from_table(tmp_path: Path) -> None:
    # given
    connection = lancedb.connect(str(tmp_path / "test_lancedb"))
    table = connection.create_table(name="test_table", schema=TestModel)

    # when
    vector_store = LanceDBVectorStore.from_table(table=table)

    # then
    assert isinstance(vector_store, LanceDBVectorStore)
    assert isinstance(vector_store._table, lancedb.db.LanceTable)
    assert vector_store._table.name == table.name
    assert connection == table._conn


@pytest.mark.skipif(
    deps is None,
    reason="Need to install lancedb locally to run this test.",
)
def test_table_exists(tmp_path: Path) -> None:
    # given
    connection = lancedb.connect(str(tmp_path / "test_lancedb"))
    table = connection.create_table(name="test_table", schema=TestModel)

    # when
    vector_store = LanceDBVectorStore.from_table(table=table)

    # then
    assert vector_store._table_exists(tbl_name=table.name)
    assert not vector_store._table_exists(tbl_name="non_existent_table")


@pytest.mark.skipif(
    deps is None,
    reason="Need to install lancedb locally to run this test.",
)
def test_table_exists_when_target_table_is_not_in_first_page(tmp_path: Path) -> None:
    # given
    connection = lancedb.connect(str(tmp_path / "test_lancedb_paged_tables"))
    created_table_names = []
    for i in range(15):
        table_name = f"test_table_{i:02d}"
        connection.create_table(name=table_name, schema=TestModel)
        created_table_names.append(table_name)

    first_page = set(connection.table_names())  # table_names() defaults to 10 items.
    paged_candidates = [
        table_name for table_name in created_table_names if table_name not in first_page
    ]
    if not paged_candidates:
        pytest.skip("table_names() is not paginated in this lancedb version.")

    target_table_name = paged_candidates[0]

    # when
    vector_store = LanceDBVectorStore(
        mode="append", table_name=target_table_name, connection=connection
    )

    # then
    assert vector_store._table is not None
    assert vector_store._table.name == target_table_name
    assert vector_store._table_exists(tbl_name=target_table_name)


@pytest.mark.skipif(
    deps is None,
    reason="Need to install lancedb locally to run this test.",
)
def test_create_index_pass(tmp_path: Path, text_node_list: list[TextNode]) -> None:
    # given
    vector_store = LanceDBVectorStore(
        uri=str(tmp_path / "test_lancedb"), mode="overwrite"
    )
    vector_store.add(text_node_list)

    # when
    vector_store.create_index(num_partitions=2, index_type="IVF_FLAT", sample_rate=2)

    # then
    assert isinstance(vector_store._table, lancedb.db.LanceTable)
    assert vector_store._table.list_indices()


@pytest.mark.skipif(
    deps is None,
    reason="Need to install lancedb locally to run this test.",
)
def test_add(tmp_path: Path, text_node_list: list[TextNode]) -> None:
    # given
    vector_store = LanceDBVectorStore(
        uri=str(tmp_path / "test_lancedb"), mode="overwrite"
    )

    # when
    vector_store.add(text_node_list)

    # then
    assert vector_store._table_exists()
    assert vector_store._table.count_rows() == len(text_node_list)


@pytest.mark.skipif(
    deps is None,
    reason="Need to install lancedb locally to run this test.",
)
def test_delete(tmp_path: Path, text_node_list: list[TextNode]) -> None:
    # given
    vector_store = LanceDBVectorStore(
        uri=str(tmp_path / "test_lancedb"), mode="overwrite"
    )
    vector_store.add(text_node_list)

    # when
    vector_store.delete(ref_doc_id="test-0")

    # then
    assert vector_store._table.count_rows() == len(text_node_list) - 1


@pytest.mark.skipif(
    deps is None,
    reason="Need to install lancedb locally to run this test.",
)
def test_delete_nodes(tmp_path: Path, text_node_list: list[TextNode]) -> None:
    # given
    vector_store = LanceDBVectorStore(
        uri=str(tmp_path / "test_lancedb"), mode="overwrite"
    )
    vector_store.add(text_node_list)

    # when
    vector_store.delete_nodes(node_ids=[text_node_list[0].id_, text_node_list[1].id_])

    # then
    assert vector_store._table.count_rows() == len(text_node_list) - 2


@pytest.mark.skipif(
    deps is None,
    reason="Need to install lancedb locally to run this test.",
)
def test_get_nodes(tmp_path: Path, text_node_list: list[TextNode]) -> None:
    # given
    vector_store = LanceDBVectorStore(
        uri=str(tmp_path / "test_lancedb"), mode="overwrite"
    )
    vector_store.add(text_node_list)

    # when
    retieved_nodes = vector_store.get_nodes(
        node_ids=[text_node_list[0].id_, text_node_list[1].id_]
    )

    # then
    assert len(retieved_nodes) == 2
    assert retieved_nodes[0].id_ == text_node_list[0].id_
    assert retieved_nodes[1].id_ == text_node_list[1].id_


@pytest.mark.skipif(
    deps is None,
    reason="Need to install lancedb locally to run this test.",
)
def test_vector_query(
    tmp_path: Path, text_node_list: list[TextNode], embed_model
) -> None:
    # given
    vector_store = LanceDBVectorStore(
        uri=str(tmp_path / "test_lancedb"), mode="overwrite"
    )
    vector_store.add(text_node_list)
    index = VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)
    retriever = index.as_retriever(similarity_top_k=1)

    # when
    response = retriever.retrieve("test1")

    # then
    assert len(response) == 1
    assert response[0].id_ == "11111111-1111-1111-1111-111111111111"


@pytest.mark.skipif(
    deps is None,
    reason="Need to install lancedb and huggingface locally to run this test.",
)
def test_fts_query(tmp_path: Path, text_node_list: list[TextNode], embed_model) -> None:
    # given
    vector_store = LanceDBVectorStore(
        uri=str(tmp_path / "test_lancedb"), mode="overwrite"
    )
    vector_store.add(text_node_list)
    index = VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)

    # when
    response = index.as_retriever(vector_store_kwargs={"query_type": "fts"}).retrieve(
        "test1"
    )

    # then
    assert len(response) == 1
    assert response[0].id_ == "11111111-1111-1111-1111-111111111111"


@pytest.mark.skipif(
    deps is None,
    reason="Need to install lancedb and huggingface locally to run this test.",
)
def test_hybrid_query(
    tmp_path: Path, text_node_list: list[TextNode], embed_model
) -> None:
    # given
    vector_store = LanceDBVectorStore(
        uri=str(tmp_path / "test_lancedb"), mode="overwrite"
    )
    vector_store.add(text_node_list)
    index = VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)

    # when
    response = index.as_retriever(
        vector_store_kwargs={"query_type": "hybrid"}, similarity_top_k=3
    ).retrieve("test1")

    # then
    assert len(response) == 3
    assert response[0].id_ == "11111111-1111-1111-1111-111111111111"


@pytest.mark.skipif(
    deps is None,
    reason="Need to install lancedb locally to run this test.",
)
@pytest.mark.parametrize(
    ("method", "kwargs"),
    [
        ("create_index", {}),
        ("delete", {"ref_doc_id": "test-0"}),
        ("delete_nodes", {"node_ids": []}),
        ("get_nodes", {}),
        ("query", {"query": VectorStoreQuery()}),
    ],
)
def test_method_table_error(
    tmp_path: Path, method: str, kwargs: dict[str, Any]
) -> None:
    # given
    vector_store = LanceDBVectorStore(
        uri=str(tmp_path / "test_lancedb"), mode="overwrite"
    )

    # when
    with pytest.raises(TableNotFoundError):
        getattr(vector_store, method)(**kwargs)


@pytest.mark.skipif(
    deps is None,
    reason="Need to install lancedb and huggingface locally to run this test.",
)
@pytest.mark.parametrize("query_type", ["fts", "hybrid"])
def test_fts_index_ready_flag(
    tmp_path: Path, text_node_list: list[TextNode], embed_model, query_type: str
) -> None:
    # given
    vector_store = LanceDBVectorStore(
        uri=str(tmp_path / "test_lancedb"),
        mode="overwrite",
    )
    vector_store.add(text_node_list)
    index = VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)

    # then - flag should be False initially
    assert vector_store._fts_index_ready is False

    # when - perform FTS | Hybrid query
    index.as_retriever(vector_store_kwargs={"query_type": query_type}).retrieve("test1")

    # then - flag should be True after FTS index is created
    assert vector_store._fts_index_ready is True

    # when - add more data
    new_node = TextNode(
        text="test4",
        id_="44444444-4444-4444-4444-444444444444",
        relationships={NodeRelationship.SOURCE: RelatedNodeInfo(node_id="test-3")},
    )
    new_node.embedding = embed_model.get_text_embedding(new_node.text)
    vector_store.add([new_node])

    # then - flag should be False after adding data
    assert vector_store._fts_index_ready is False

    # when - perform another FTS | Hybrid query
    index.as_retriever(vector_store_kwargs={"query_type": query_type}).retrieve("test4")

    # then - flag should be True again after FTS index is recreated
    assert vector_store._fts_index_ready is True


@pytest.mark.skipif(
    deps is None,
    reason="Need to install lancedb locally to run this test.",
)
def test_filter_fixes(tmp_path: Path, embed_model) -> None:
    """
    Test specifically for the bug fixes:
    1. Metadata filtering on existing table (where metadata_keys might be None initially).
    2. List values in filters (checking correct quoting).
    """
    uri = str(tmp_path / "test_lancedb_filters_fixed")
    vector_store = LanceDBVectorStore(uri=uri, mode="overwrite")

    nodes = [
        TextNode(
            text="node1",
            metadata={"category": "book", "year": 2000},
            embedding=embed_model.get_text_embedding("node1"),
        ),
        TextNode(
            text="node2",
            metadata={"category": "article", "year": 2010},
            embedding=embed_model.get_text_embedding("node2"),
        ),
        TextNode(
            text="node3",
            metadata={"category": "paper", "year": 2020},
            embedding=embed_model.get_text_embedding("node3"),
        ),
    ]
    vector_store.add(nodes)

    vector_store_existing = LanceDBVectorStore(uri=uri)

    filters_str = MetadataFilters(
        filters=[
            MetadataFilter(
                key="category",
                value=["book", "paper"],
                operator=FilterOperator.IN,
            )
        ]
    )

    res_str = vector_store_existing.get_nodes(filters=filters_str)
    assert len(res_str) == 2
    ids_str = sorted([n.text for n in res_str])
    assert ids_str == ["node1", "node3"]

    filters_int = MetadataFilters(
        filters=[
            MetadataFilter(key="year", value=[2000, 2020], operator=FilterOperator.IN)
        ]
    )

    res_int = vector_store_existing.get_nodes(filters=filters_int)
    assert len(res_int) == 2
    ids_int = sorted([n.text for n in res_int])
    assert ids_int == ["node1", "node3"]


def test_to_lance_filter_operators() -> None:
    """NE means not equal, string values are escaped and NIN is supported."""

    def build(key, value, operator):
        filters = MetadataFilters(
            filters=[MetadataFilter(key=key, value=value, operator=operator)]
        )
        return _to_lance_filter(filters, None)

    assert build("author", "Ann", FilterOperator.NE) == "metadata.author != 'Ann'"
    assert build("year", 2000, FilterOperator.NE) == "metadata.year != 2000"
    assert (
        build("author", "O'Brien", FilterOperator.EQ) == "metadata.author = 'O''Brien'"
    )
    assert (
        build("title", "Children's", FilterOperator.TEXT_MATCH)
        == "metadata.title LIKE '%Children''s%'"
    )
    assert (
        build("year", [2000, 2010], FilterOperator.NIN)
        == "metadata.year NOT IN (2000,2010)"
    )
    assert build("tag", [], FilterOperator.IN) == "false"
    assert build("tag", [], FilterOperator.NIN) == "true"
    assert (
        build("file_name", "my_file", FilterOperator.TEXT_MATCH)
        == "metadata.file_name LIKE '%my\\_file%'"
    )
    assert (
        build("file_name", "50%", FilterOperator.TEXT_MATCH)
        == "metadata.file_name LIKE '%50\\%%'"
    )
    assert (
        build("file_path", "C:\\docs", FilterOperator.TEXT_MATCH)
        == "metadata.file_path LIKE '%C:\\\\docs%'"
    )
    with pytest.raises(ValueError, match="not supported"):
        build("tags", ["a"], FilterOperator.ANY)
    assert (
        build("author", ["Ann", "O'Brien"], FilterOperator.NE)
        == "metadata.author NOT IN ('Ann','O''Brien')"
    )
    assert (
        build("year", [2000, 2010], FilterOperator.EQ) == "metadata.year IN (2000,2010)"
    )
    assert build("tag", [], FilterOperator.EQ) == "false"
    assert build("tag", [], FilterOperator.NE) == "true"
    with pytest.raises(ValueError, match="does not take a list"):
        build("year", [2000, 2010], FilterOperator.GT)


@pytest.mark.skipif(
    deps is None,
    reason="Need to install lancedb locally to run this test.",
)
def test_filter_ne_nin_and_quotes(tmp_path: Path, embed_model) -> None:
    """NE excludes only exact matches, and apostrophes do not break filters."""
    uri = str(tmp_path / "test_lancedb_filter_ne_nin")
    vector_store = LanceDBVectorStore(uri=uri, mode="overwrite")
    nodes = [
        TextNode(
            text=f"node{i}",
            metadata={"author": author, "year": year},
            embedding=embed_model.get_text_embedding(f"node{i}"),
        )
        for i, (author, year) in enumerate(
            [("Ann", 2000), ("Annabel", 2010), ("O'Brien", 2020)], start=1
        )
    ]
    vector_store.add(nodes)

    def texts(*filters: MetadataFilter) -> list[str]:
        found = vector_store.get_nodes(filters=MetadataFilters(filters=list(filters)))
        return sorted(n.text for n in found)

    assert texts(
        MetadataFilter(key="author", value="Ann", operator=FilterOperator.NE)
    ) == ["node2", "node3"]
    assert texts(
        MetadataFilter(key="author", value="O'Brien", operator=FilterOperator.EQ)
    ) == ["node3"]
    assert texts(
        MetadataFilter(key="year", value=[2000, 2020], operator=FilterOperator.NIN)
    ) == ["node2"]
    assert texts(
        MetadataFilter(
            key="author", value=["Ann", "O'Brien"], operator=FilterOperator.NE
        )
    ) == ["node2"]
    assert texts(
        MetadataFilter(key="author", value=["Ann"], operator=FilterOperator.NE)
    ) == ["node2", "node3"]
    assert texts(
        MetadataFilter(key="year", value=[2000, 2020], operator=FilterOperator.EQ)
    ) == ["node1", "node3"]


@pytest.mark.skipif(
    deps is None,
    reason="Need to install lancedb locally to run this test.",
)
def test_filter_text_match_literal_and_empty_lists(tmp_path: Path, embed_model) -> None:
    """TEXT_MATCH treats %, _ and backslashes literally, and empty IN/NIN work."""
    uri = str(tmp_path / "test_lancedb_text_match")
    vector_store = LanceDBVectorStore(uri=uri, mode="overwrite")
    names = ["my_file.txt", "myXfile.txt", "50%.txt", "500.txt", "C:\\docs\\a_b.txt"]
    vector_store.add(
        [
            TextNode(
                text=name,
                metadata={"file_name": name},
                embedding=embed_model.get_text_embedding(name),
            )
            for name in names
        ]
    )

    def texts(value, operator: FilterOperator) -> list[str]:
        metadata_filter = MetadataFilter(
            key="file_name", value=value, operator=operator
        )
        found = vector_store.get_nodes(
            filters=MetadataFilters(filters=[metadata_filter])
        )
        return sorted(n.text for n in found)

    assert texts("my_file", FilterOperator.TEXT_MATCH) == ["my_file.txt"]
    assert texts("50%", FilterOperator.TEXT_MATCH) == ["50%.txt"]
    assert texts("C:\\docs", FilterOperator.TEXT_MATCH) == ["C:\\docs\\a_b.txt"]
    assert texts([], FilterOperator.IN) == []
    assert texts([], FilterOperator.NIN) == sorted(names)

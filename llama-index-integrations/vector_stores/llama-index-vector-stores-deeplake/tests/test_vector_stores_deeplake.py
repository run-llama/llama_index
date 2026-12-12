import os

import jwt  # noqa
import pytest
from llama_index.core import Document
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores.types import (
    BasePydanticVectorStore,
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
)
from llama_index.core.vector_stores.utils import node_to_metadata_dict
from llama_index.vector_stores.deeplake import DeepLakeVectorStore


def test_class():
    names_of_base_classes = [b.__name__ for b in DeepLakeVectorStore.__mro__]
    assert BasePydanticVectorStore.__name__ in names_of_base_classes


@pytest.fixture()
def vs_ids():
    vs = DeepLakeVectorStore(dataset_path="mem://test", overwrite=True)
    ids = vs.add(
        nodes=[
            Document(text="Doc 1", embedding=[1, 2, 1], metadata={"a": "1", "b": 10}),
            Document(text="Doc 2", embedding=[1, 2, 2], metadata={"a": "2", "b": 11}),
            Document(text="Doc 3", embedding=[1, 2, 3], metadata={"a": "3", "b": 12}),
        ]
    )
    yield (vs, ids)
    vs.clear()


@pytest.mark.skipif(
    os.getenv("GITHUB_ACTIONS") == "true", reason="tests are flaky on Github runners"
)
def test_filters(vs_ids):
    vs, ids = vs_ids

    nodes = vs.get_nodes(node_ids=[ids[0], ids[2]])
    assert [x.text for x in nodes] == ["Doc 1", "Doc 3"]

    nodes = vs.get_nodes(node_ids=["a"])
    assert len(nodes) == 0

    nodes = vs.get_nodes(
        filters=MetadataFilters(filters=[MetadataFilter(key="a", value="2")])
    )
    assert [x.text for x in nodes] == ["Doc 2"]

    nodes = vs.get_nodes(
        filters=MetadataFilters(
            filters=[
                MetadataFilter(key="a", value="2"),
                MetadataFilter(key="a", value="3"),
            ]
        )
    )
    assert [x.text for x in nodes] == []

    nodes = vs.get_nodes(
        filters=MetadataFilters(
            condition=FilterCondition.OR,
            filters=[
                MetadataFilter(key="a", value="2"),
                MetadataFilter(key="a", value="3"),
            ],
        )
    )
    assert [x.text for x in nodes] == ["Doc 2", "Doc 3"]

    nodes = vs.get_nodes(
        filters=MetadataFilters(
            condition=FilterCondition.OR,
            filters=[
                MetadataFilter(key="a", value="2"),
                MetadataFilter(key="a", value="3"),
            ],
        )
    )
    assert [x.text for x in nodes] == ["Doc 2", "Doc 3"]

    nodes = vs.get_nodes(
        filters=MetadataFilters(
            filters=[
                MetadataFilter(key="b", value=10, operator=FilterOperator.GT),
            ]
        )
    )
    assert [x.text for x in nodes] == ["Doc 2", "Doc 3"]

    nodes = vs.get_nodes(
        filters=MetadataFilters(
            filters=[
                MetadataFilter(key="b", value=11, operator=FilterOperator.LTE),
            ]
        )
    )
    assert [x.text for x in nodes] == ["Doc 1", "Doc 2"]


@pytest.mark.skipif(
    os.getenv("GITHUB_ACTIONS") == "true", reason="tests are flaky on Github runners"
)
def test_delete_id(vs_ids):
    vs, ids = vs_ids
    vs.delete_nodes(node_ids=[ids[0], ids[2]])
    assert [x.text for x in vs.get_nodes()] == ["Doc 2"]


@pytest.mark.skipif(
    os.getenv("GITHUB_ACTIONS") == "true", reason="tests are flaky on Github runners"
)
def test_delete_filter(vs_ids):
    vs, ids = vs_ids
    vs.delete_nodes(
        filters=MetadataFilters(
            filters=[
                MetadataFilter(key="b", value=10, operator=FilterOperator.GT),
            ]
        )
    )
    assert [x.text for x in vs.get_nodes()] == ["Doc 1"]


@pytest.mark.skipif(
    os.getenv("GITHUB_ACTIONS") == "true", reason="tests are flaky on Github runners"
)
def test_get_nodes_empty_ids(vs_ids):
    vs, ids = vs_ids
    assert vs.get_nodes(node_ids=[]) == []


@pytest.mark.skipif(
    os.getenv("GITHUB_ACTIONS") == "true", reason="tests are flaky on Github runners"
)
def test_delete_empty_ids_with_filter(vs_ids):
    vs, ids = vs_ids
    vs.delete_nodes(
        node_ids=[],
        filters=MetadataFilters(filters=[MetadataFilter(key="a", value="1")]),
    )
    assert [x.text for x in vs.get_nodes()] == ["Doc 1", "Doc 2", "Doc 3"]


@pytest.mark.skipif(
    os.getenv("GITHUB_ACTIONS") == "true", reason="tests are flaky on Github runners"
)
def test_filter_on_missing_key(vs_ids):
    vs, ids = vs_ids
    vs.add(nodes=[Document(text="Doc 4", embedding=[1, 2, 4], metadata={"a": "4"})])
    nodes = vs.get_nodes(
        filters=MetadataFilters(filters=[MetadataFilter(key="b", value=11)])
    )
    assert [x.text for x in nodes] == ["Doc 2"]


class _FakeVectorStore:
    """Stands in for DeepLake's VectorStore: returns stored rows, records calls."""

    def __init__(self, nodes):
        self.rows = [
            node_to_metadata_dict(node, remove_text=False, flat_metadata=False)
            for node in nodes
        ]
        self.searches = []
        self.deleted = []

    def search(self, filter):
        self.searches.append(filter)
        ids = filter.get("id")
        rows = self.rows if ids is None else [r for r in self.rows if r["id"] in ids]
        return {"metadata": rows}

    def delete(self, ids):
        self.deleted.append(ids)


@pytest.fixture()
def fake_vs():
    vs = DeepLakeVectorStore.model_construct()
    vs.vectorstore = _FakeVectorStore(
        [
            TextNode(text="Doc 1", id_="1", metadata={"a": "1"}),
            TextNode(text="Doc 2", id_="2", metadata={"a": "2", "b": 11}),
        ]
    )
    return vs


def test_get_nodes_empty_ids_does_not_search(fake_vs):
    assert fake_vs.get_nodes(node_ids=[]) == []
    assert fake_vs.vectorstore.searches == []


def test_delete_nodes_empty_ids_with_filter_deletes_nothing(fake_vs):
    fake_vs.delete_nodes(
        node_ids=[],
        filters=MetadataFilters(filters=[MetadataFilter(key="a", value="1")]),
    )
    assert fake_vs.vectorstore.deleted == []


def test_delete_nodes_empty_ids_deletes_nothing(fake_vs):
    fake_vs.delete_nodes(node_ids=[])
    assert fake_vs.vectorstore.deleted == []


@pytest.mark.parametrize(
    ("operator", "value", "expected"),
    [
        (FilterOperator.EQ, 11, ["Doc 2"]),
        (FilterOperator.GT, 5, ["Doc 2"]),
        (FilterOperator.IN, [11], ["Doc 2"]),
        (FilterOperator.NE, 11, ["Doc 1"]),
        (FilterOperator.NIN, [11], ["Doc 1"]),
        (FilterOperator.IS_EMPTY, None, ["Doc 1"]),
    ],
)
def test_filter_on_key_missing_from_some_nodes(fake_vs, operator, value, expected):
    nodes = fake_vs.get_nodes(
        filters=MetadataFilters(
            filters=[MetadataFilter(key="b", operator=operator, value=value)]
        )
    )
    assert [x.text for x in nodes] == expected


@pytest.mark.parametrize(
    ("operator", "value", "expected"),
    [
        (FilterOperator.NIN, ["1"], ["Doc 2"]),
        (FilterOperator.TEXT_MATCH, "2", ["Doc 2"]),
    ],
)
def test_nin_and_text_match_filters(fake_vs, operator, value, expected):
    nodes = fake_vs.get_nodes(
        filters=MetadataFilters(
            filters=[MetadataFilter(key="a", operator=operator, value=value)]
        )
    )
    assert [x.text for x in nodes] == expected


def test_is_empty_filter_matches_empty_values():
    vs = DeepLakeVectorStore.model_construct()
    vs.vectorstore = _FakeVectorStore(
        [
            TextNode(text=text, metadata=metadata)
            for text, metadata in [
                ("missing", {}),
                ("none", {"a": None}),
                ("empty string", {"a": ""}),
                ("empty list", {"a": []}),
                ("zero", {"a": 0}),
                ("false", {"a": False}),
                ("text", {"a": "1"}),
            ]
        ]
    )
    nodes = vs.get_nodes(
        filters=MetadataFilters(
            filters=[
                MetadataFilter(key="a", operator=FilterOperator.IS_EMPTY, value=None)
            ]
        )
    )
    assert [x.text for x in nodes] == ["missing", "none", "empty string", "empty list"]

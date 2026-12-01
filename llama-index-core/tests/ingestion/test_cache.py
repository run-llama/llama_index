from typing import Any, Dict, List, Sequence
from unittest import mock

from llama_index.core.extractors.interface import BaseExtractor
from llama_index.core.ingestion import IngestionCache
from llama_index.core.ingestion.pipeline import get_transformation_hash
from llama_index.core.schema import BaseNode, TextNode, TransformComponent


class DummyTransform(TransformComponent):
    def __call__(self, nodes: List[BaseNode], **kwargs: Any) -> List[BaseNode]:
        for node in nodes:
            node.set_content(node.get_content() + "\nTESTTEST")
        return nodes


class OtherDummyTransform(TransformComponent):
    def __call__(self, nodes: List[BaseNode], **kwargs: Any) -> List[BaseNode]:
        return nodes


class NamedTransform(DummyTransform):
    @classmethod
    def class_name(cls) -> str:
        return "NamedTransform"


class RenamedTransform(DummyTransform):
    @classmethod
    def class_name(cls) -> str:
        return "NamedTransform"


class UppercaseExtractor(BaseExtractor):
    async def aextract(self, nodes: Sequence[BaseNode]) -> List[Dict]:
        return [{"upper": node.get_content().upper()} for node in nodes]


class LengthExtractor(BaseExtractor):
    async def aextract(self, nodes: Sequence[BaseNode]) -> List[Dict]:
        return [{"length": len(node.get_content())} for node in nodes]


def test_cache() -> None:
    cache = IngestionCache()
    transformation = DummyTransform()

    node = TextNode(text="dummy")
    hash = get_transformation_hash([node], transformation)

    new_nodes = transformation([node])
    cache.put(hash, new_nodes)

    cache_hit = cache.get(hash)
    assert cache_hit is not None
    assert cache_hit[0].get_content() == new_nodes[0].get_content()

    new_hash = get_transformation_hash(new_nodes, transformation)
    assert cache.get(new_hash) is None


def test_cache_clear() -> None:
    cache = IngestionCache()
    transformation = DummyTransform()

    node = TextNode(text="dummy")
    hash = get_transformation_hash([node], transformation)

    new_nodes = transformation([node])
    cache.put(hash, new_nodes)

    cache_hit = cache.get(hash)
    assert cache_hit is not None

    cache.clear()
    assert cache.get(hash) is None


def test_transformation_hash_differs_between_unnamed_transformations() -> None:
    # neither class overrides class_name(), so they serialize identically
    assert DummyTransform().to_dict() == OtherDummyTransform().to_dict()

    nodes = [TextNode(text="dummy")]
    hash = get_transformation_hash(nodes, DummyTransform())

    assert hash != get_transformation_hash(nodes, OtherDummyTransform())
    assert hash == get_transformation_hash(nodes, DummyTransform())


def test_transformation_hash_follows_declared_class_name() -> None:
    # a declared class_name() stays the identity, so renaming or moving such a
    # class does not invalidate its cache entries
    nodes = [TextNode(text="dummy")]

    assert get_transformation_hash(nodes, NamedTransform()) == get_transformation_hash(
        nodes, RenamedTransform()
    )


def test_transformation_hash_differs_between_subclasses_inheriting_a_class_name() -> (
    None
):
    # both inherit `class_name()` from BaseExtractor, so they serialize identically
    assert UppercaseExtractor.class_name() == LengthExtractor.class_name()
    assert UppercaseExtractor().to_dict() == LengthExtractor().to_dict()

    nodes = [TextNode(text="dummy")]

    assert get_transformation_hash(
        nodes, UppercaseExtractor()
    ) != get_transformation_hash(nodes, LengthExtractor())


def test_transformation_hash_is_the_same_in_a_spawned_worker() -> None:
    # a class defined in the entry script is `__main__.X` in the parent process
    # and `__mp_main__.X` in a worker started with the `spawn` start method
    nodes = [TextNode(text="dummy")]

    with mock.patch.object(OtherDummyTransform, "__module__", "__main__"):
        parent_hash = get_transformation_hash(nodes, OtherDummyTransform())
    with mock.patch.object(OtherDummyTransform, "__module__", "__mp_main__"):
        worker_hash = get_transformation_hash(nodes, OtherDummyTransform())

    assert parent_hash == worker_hash
    assert parent_hash != get_transformation_hash(nodes, OtherDummyTransform())

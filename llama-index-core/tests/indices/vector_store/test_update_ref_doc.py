"""An update that fails during preparation must not remove the old document."""

from typing import Any, List, Sequence

import pytest

from llama_index.core.embeddings import MockEmbedding
from llama_index.core.indices.list.base import SummaryIndex
from llama_index.core.indices.vector_store.base import VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import BaseNode, Document, TransformComponent


class FlakyEmbedding(MockEmbedding):
    fail: bool = False
    calls: int = 0

    def _get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        self.calls += len(texts)
        if self.fail:
            raise TimeoutError("embedding service unavailable")
        return [[1.0] * self.embed_dim for _ in texts]

    async def _aget_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        return self._get_text_embeddings(texts)


class FlakyTransform(TransformComponent):
    fail: bool = False

    def __call__(self, nodes: Sequence[BaseNode], **kwargs: Any) -> Sequence[BaseNode]:
        if self.fail:
            raise ValueError("cannot parse")
        return nodes


def _texts(index: Any) -> List[str]:
    nodes = index.as_retriever(similarity_top_k=10).retrieve("query")
    return sorted(n.node.get_content() for n in nodes)


async def _update(index: Any, method: str, document: Document) -> None:
    if method == "update_ref_doc":
        index.update_ref_doc(document)
    elif method == "aupdate_ref_doc":
        await index.aupdate_ref_doc(document)
    elif method == "refresh_ref_docs":
        index.refresh_ref_docs([document])
    else:
        await index.arefresh_ref_docs([document])


METHODS = ["update_ref_doc", "aupdate_ref_doc", "refresh_ref_docs", "arefresh_ref_docs"]


@pytest.mark.asyncio
@pytest.mark.parametrize("method", METHODS)
async def test_failed_embedding_keeps_old_document(method: str) -> None:
    embed_model = FlakyEmbedding(embed_dim=4)
    index = VectorStoreIndex.from_documents(
        [Document(id_="a", text="old"), Document(id_="b", text="other")],
        embed_model=embed_model,
    )
    old_hash = index.docstore.get_document_hash("a")

    embed_model.fail = True
    with pytest.raises(TimeoutError):
        await _update(index, method, Document(id_="a", text="new"))
    embed_model.fail = False

    assert _texts(index) == ["old", "other"]
    assert index.docstore.get_document_hash("a") == old_hash

    # retrying works and embeds the new text only once
    embed_model.calls = 0
    await _update(index, method, Document(id_="a", text="new"))
    assert embed_model.calls == 1
    assert _texts(index) == ["new", "other"]


@pytest.mark.asyncio
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("index_cls", [VectorStoreIndex, SummaryIndex])
async def test_failed_transformation_keeps_old_document(
    index_cls: Any, method: str
) -> None:
    transform = FlakyTransform()
    index = index_cls.from_documents(
        [Document(id_="a", text="old")],
        transformations=[SentenceSplitter(), transform],
        embed_model=MockEmbedding(embed_dim=4),
    )

    transform.fail = True
    with pytest.raises(ValueError):
        await _update(index, method, Document(id_="a", text="new"))

    assert "a" in index.ref_doc_info
    assert _texts(index) == ["old"]


class RenameTransform(TransformComponent):
    new_id: str = "a"

    def __call__(self, nodes: Sequence[BaseNode], **kwargs: Any) -> Sequence[BaseNode]:
        for node in nodes:
            node.id_ = self.new_id
        return nodes


@pytest.mark.asyncio
@pytest.mark.parametrize("method", METHODS)
async def test_old_document_is_deleted_if_transformation_changes_its_id(
    method: str,
) -> None:
    transform = RenameTransform()
    index = VectorStoreIndex.from_documents(
        [Document(id_="a", text="old")],
        transformations=[transform, SentenceSplitter()],
        embed_model=MockEmbedding(embed_dim=4),
    )

    transform.new_id = "renamed"
    await _update(index, method, Document(id_="a", text="new"))

    assert _texts(index) == ["new"]

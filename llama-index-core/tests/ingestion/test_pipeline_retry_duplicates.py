"""
Regression tests for duplicate chunks after a failed docstore write.

Covers https://github.com/run-llama/llama_index/issues/25164.
"""

import pytest
from llama_index.core import Document, MockEmbedding
from llama_index.core.ingestion import DocstoreStrategy, IngestionPipeline
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import NodeRelationship, RelatedNodeInfo, TextNode
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.core.vector_stores import SimpleVectorStore

LONG_TEXT = "Sentence number one is here. " * 400


class FailsOnceDocumentStore(SimpleDocumentStore):
    """The first hash write, which happens after the vectors are stored, fails."""

    failed: bool = False

    def set_document_hashes(self, *args, **kwargs):
        if not self.failed:
            self.failed = True
            raise ConnectionError("injected")
        super().set_document_hashes(*args, **kwargs)

    async def aset_document_hashes(self, *args, **kwargs):
        if not self.failed:
            self.failed = True
            raise ConnectionError("injected")
        await super().aset_document_hashes(*args, **kwargs)


def _pipeline(docstore, vector_store, splitter=None, strategy=DocstoreStrategy.UPSERTS):
    # New pipeline object per attempt, as after a worker restart.
    return IngestionPipeline(
        transformations=[splitter or SentenceSplitter(), MockEmbedding(embed_dim=4)],
        docstore=docstore,
        vector_store=vector_store,
        docstore_strategy=strategy,
    )


@pytest.mark.parametrize("text", ["One short document, one chunk.", LONG_TEXT])
def test_retry_after_failed_docstore_write_does_not_duplicate_vectors(text):
    docstore, vector_store = FailsOnceDocumentStore(), SimpleVectorStore()
    documents = [Document(text=text, id_="doc-1")]

    with pytest.raises(ConnectionError):
        _pipeline(docstore, vector_store).run(documents=documents)
    stored_after_failure = len(vector_store.data.embedding_dict)
    assert stored_after_failure >= 1

    _pipeline(docstore, vector_store).run(documents=documents)
    assert len(vector_store.data.embedding_dict) == stored_after_failure

    _pipeline(docstore, vector_store).run(documents=documents)
    assert len(vector_store.data.embedding_dict) == stored_after_failure


@pytest.mark.asyncio
async def test_async_retry_after_failed_docstore_write_does_not_duplicate_vectors():
    docstore, vector_store = FailsOnceDocumentStore(), SimpleVectorStore()
    documents = [Document(text=LONG_TEXT, id_="doc-1")]

    with pytest.raises(ConnectionError):
        await _pipeline(docstore, vector_store).arun(documents=documents)
    stored_after_failure = len(vector_store.data.embedding_dict)

    await _pipeline(docstore, vector_store).arun(documents=documents)
    assert len(vector_store.data.embedding_dict) == stored_after_failure


def test_retry_keeps_prev_next_relationships_pointing_at_stored_chunks():
    docstore, vector_store = FailsOnceDocumentStore(), SimpleVectorStore()
    documents = [Document(text=LONG_TEXT, id_="doc-1")]
    with pytest.raises(ConnectionError):
        _pipeline(docstore, vector_store).run(documents=documents)
    nodes = _pipeline(docstore, vector_store).run(documents=documents)

    stored = set(vector_store.data.embedding_dict)
    assert len(nodes) > 1
    assert {node.node_id for node in nodes} == stored
    for node in nodes:
        if node.prev_node is not None:
            assert node.prev_node.node_id in stored
        if node.next_node is not None:
            assert node.next_node.node_id in stored


def test_custom_id_func_is_preserved():
    docstore, vector_store = SimpleDocumentStore(), SimpleVectorStore()
    splitter = SentenceSplitter(id_func=lambda i, doc: f"custom-{doc.id_}-{i}")
    nodes = _pipeline(docstore, vector_store, splitter).run(
        documents=[Document(text=LONG_TEXT, id_="doc-1")]
    )
    assert [node.node_id for node in nodes] == [
        f"custom-doc-1-{i}" for i in range(len(nodes))
    ]


def test_pre_chunked_nodes_keep_their_ids():
    docstore, vector_store = SimpleDocumentStore(), SimpleVectorStore()
    chunks = []
    for node_id in ("c1", "c2"):
        node = TextNode(text=f"part {node_id}", id_=node_id)
        node.relationships[NodeRelationship.SOURCE] = RelatedNodeInfo(node_id="doc-9")
        chunks.append(node)

    pipeline = IngestionPipeline(
        transformations=[MockEmbedding(embed_dim=4)],
        docstore=docstore,
        vector_store=vector_store,
        docstore_strategy=DocstoreStrategy.UPSERTS,
    )
    pipeline.run(nodes=chunks)
    assert set(vector_store.data.embedding_dict) == {"c1", "c2"}


def test_changed_document_still_replaces_previous_chunks():
    docstore, vector_store = SimpleDocumentStore(), SimpleVectorStore()
    _pipeline(docstore, vector_store).run(
        documents=[Document(text=LONG_TEXT, id_="doc-1")]
    )
    first_count = len(vector_store.data.embedding_dict)
    _pipeline(docstore, vector_store).run(
        documents=[Document(text=LONG_TEXT + " A changed ending.", id_="doc-1")]
    )
    second = set(vector_store.data.embedding_dict)
    # Unchanged leading chunks keep their repeatable ids; the changed tail chunk
    # is replaced, so the total does not grow.
    assert len(second) == first_count
    _pipeline(docstore, vector_store).run(
        documents=[Document(text=LONG_TEXT + " A changed ending.", id_="doc-1")]
    )
    assert set(vector_store.data.embedding_dict) == second

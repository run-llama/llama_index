"""
Regression tests for duplicate chunks after a failed docstore write.

Covers https://github.com/run-llama/llama_index/issues/25164.
"""

import itertools

import pytest
from llama_index.core import Document, MockEmbedding
from llama_index.core.ingestion import DocstoreStrategy, IngestionPipeline
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import (
    ImageNode,
    IndexNode,
    MediaResource,
    Node,
    NodeRelationship,
    RelatedNodeInfo,
    TextNode,
    TransformComponent,
)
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


def test_retry_with_per_run_metadata_does_not_duplicate_vectors():
    run_counter = itertools.count(100001)

    class AddIndexedAt(TransformComponent):
        def __call__(self, nodes, **kwargs):
            stamp = str(next(run_counter))
            for node in nodes:
                node.metadata["indexed_at"] = stamp
            return nodes

    docstore, vector_store = FailsOnceDocumentStore(), SimpleVectorStore()
    documents = [Document(text=LONG_TEXT, id_="doc-1")]

    def ingest():
        return IngestionPipeline(
            transformations=[
                SentenceSplitter(chunk_size=64, chunk_overlap=0),
                AddIndexedAt(),
                MockEmbedding(embed_dim=4),
            ],
            docstore=docstore,
            vector_store=vector_store,
            docstore_strategy=DocstoreStrategy.UPSERTS,
        ).run(documents=documents)

    with pytest.raises(ConnectionError):
        ingest()
    stored_after_failure = len(vector_store.data.embedding_dict)
    assert stored_after_failure > 1

    ingest()
    assert len(vector_store.data.embedding_dict) == stored_after_failure


def test_index_node_embedded_obj_relationships_are_updated():
    class FakeElementParser(TransformComponent):
        def __call__(self, nodes, **kwargs):
            doc = nodes[0]
            intro = TextNode(text="intro")
            intro.relationships[NodeRelationship.SOURCE] = RelatedNodeInfo(
                node_id=doc.id_
            )
            closing = TextNode(text="closing")
            closing.relationships[NodeRelationship.SOURCE] = RelatedNodeInfo(
                node_id=doc.id_
            )
            table = TextNode(text="| a | b |\n| 1 | 2 |")
            table.relationships[NodeRelationship.PREVIOUS] = RelatedNodeInfo(
                node_id=intro.node_id
            )
            table.relationships[NodeRelationship.NEXT] = RelatedNodeInfo(
                node_id=closing.node_id
            )
            nested_table = TextNode(text="nested detail")
            nested_table.relationships[NodeRelationship.PREVIOUS] = RelatedNodeInfo(
                node_id=intro.node_id
            )
            nested_index = IndexNode(
                text="nested summary",
                index_id="nested-1",
                obj=nested_table,
            )
            nested_index.relationships[NodeRelationship.PREVIOUS] = RelatedNodeInfo(
                node_id=intro.node_id
            )
            nested_index.relationships[NodeRelationship.NEXT] = RelatedNodeInfo(
                node_id=closing.node_id
            )
            index_node = IndexNode(
                text="table summary",
                index_id="tbl-1",
                obj=table,
            )
            index_node.relationships[NodeRelationship.SOURCE] = RelatedNodeInfo(
                node_id=doc.id_
            )
            wrapper = IndexNode(
                text="outer summary",
                index_id="outer-1",
                obj=nested_index,
            )
            wrapper.relationships[NodeRelationship.SOURCE] = RelatedNodeInfo(
                node_id=doc.id_
            )
            return [intro, index_node, wrapper, closing]

    docstore, vector_store = SimpleDocumentStore(), SimpleVectorStore()
    nodes = IngestionPipeline(
        transformations=[FakeElementParser(), MockEmbedding(embed_dim=4)],
        docstore=docstore,
        vector_store=vector_store,
        docstore_strategy=DocstoreStrategy.UPSERTS,
    ).run(documents=[Document(text="full doc", id_="doc-1")])

    intro, index_node, wrapper, closing = nodes
    assert (
        index_node.obj.relationships[NodeRelationship.PREVIOUS].node_id == intro.node_id
    )
    assert (
        index_node.obj.relationships[NodeRelationship.NEXT].node_id == closing.node_id
    )
    assert wrapper.obj.relationships[NodeRelationship.PREVIOUS].node_id == intro.node_id
    assert wrapper.obj.relationships[NodeRelationship.NEXT].node_id == closing.node_id
    assert (
        wrapper.obj.obj.relationships[NodeRelationship.PREVIOUS].node_id
        == intro.node_id
    )


def test_chunk_content_identity_ignores_metadata_for_multimodal_and_image_nodes():
    n1 = Node(
        image_resource=MediaResource(path="a.png"),
        metadata={"indexed_at": "1"},
    )
    n2 = Node(
        image_resource=MediaResource(path="a.png"),
        metadata={"indexed_at": "2"},
    )
    n3 = Node(
        image_resource=MediaResource(path="b.png"),
        metadata={"indexed_at": "1"},
    )
    assert IngestionPipeline._chunk_content_identity(
        n1
    ) == IngestionPipeline._chunk_content_identity(n2)
    assert IngestionPipeline._chunk_content_identity(
        n1
    ) != IngestionPipeline._chunk_content_identity(n3)

    img1 = ImageNode(image_path="a.png", metadata={"indexed_at": "1"})
    img2 = ImageNode(image_path="a.png", metadata={"indexed_at": "2"})
    img3 = ImageNode(image_path="b.png", metadata={"indexed_at": "1"})
    assert IngestionPipeline._chunk_content_identity(
        img1
    ) == IngestionPipeline._chunk_content_identity(img2)
    assert IngestionPipeline._chunk_content_identity(
        img1
    ) != IngestionPipeline._chunk_content_identity(img3)

from multiprocessing import cpu_count
from pathlib import Path
from typing import Sequence, Any

import pytest
from llama_index.core.embeddings.mock_embed_model import MockEmbedding
from llama_index.core.extractors import KeywordExtractor
from llama_index.core.ingestion.pipeline import IngestionPipeline, DocstoreStrategy
from llama_index.core.llms.mock import MockLLM
from llama_index.core.node_parser import SentenceSplitter, MarkdownElementNodeParser
from llama_index.core.readers import ReaderConfig, StringIterableReader
from llama_index.core.schema import (
    Document,
    TransformComponent,
    BaseNode,
    TextNode,
    NodeRelationship,
    RelatedNodeInfo,
)
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.core.vector_stores import SimpleVectorStore


def test_build_pipeline() -> None:
    pipeline = IngestionPipeline(
        readers=[
            ReaderConfig(
                reader=StringIterableReader(),
                reader_kwargs={"texts": ["This is a test."]},
            )
        ],
        documents=[Document.example()],
        transformations=[
            SentenceSplitter(),
            KeywordExtractor(llm=MockLLM()),
            MockEmbedding(embed_dim=8),
        ],
    )

    assert len(pipeline.transformations) == 3


def test_run_pipeline() -> None:
    pipeline = IngestionPipeline(
        readers=[
            ReaderConfig(
                reader=StringIterableReader(),
                reader_kwargs={"texts": ["This is a test."]},
            )
        ],
        documents=[Document.example()],
        transformations=[
            SentenceSplitter(),
            KeywordExtractor(llm=MockLLM()),
        ],
    )

    nodes = pipeline.run()

    assert len(nodes) == 2
    assert len(nodes[0].metadata) > 0


def test_run_pipeline_with_ref_doc_id():
    documents = [
        Document(text="one", doc_id="1"),
    ]
    pipeline = IngestionPipeline(
        documents=documents,
        transformations=[
            MarkdownElementNodeParser(),
            SentenceSplitter(),
            MockEmbedding(embed_dim=8),
        ],
    )

    nodes = pipeline.run()

    assert len(nodes) == 1
    assert nodes[0].ref_doc_id == "1"


def test_save_load_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)

    documents = [
        Document(text="one", doc_id="1"),
        Document(text="two", doc_id="2"),
        Document(text="one", doc_id="1"),
    ]

    pipeline = IngestionPipeline(
        transformations=[
            SentenceSplitter(chunk_size=25, chunk_overlap=0),
        ],
        docstore=SimpleDocumentStore(),
        docstore_strategy=DocstoreStrategy.DUPLICATES_ONLY,
    )

    nodes = pipeline.run(documents=documents)
    assert len(nodes) == 2
    assert pipeline.docstore is not None
    assert len(pipeline.docstore.docs) == 2

    # dedup will catch the last node
    nodes = pipeline.run(documents=[documents[-1]])
    assert len(nodes) == 0
    assert pipeline.docstore is not None
    assert len(pipeline.docstore.docs) == 2

    # test save/load
    pipeline.persist("./test_pipeline")

    pipeline2 = IngestionPipeline(
        transformations=[
            SentenceSplitter(chunk_size=25, chunk_overlap=0),
        ],
    )

    pipeline2.load("./test_pipeline")

    # dedup will catch the last node
    nodes = pipeline.run(documents=[documents[-1]])
    assert len(nodes) == 0
    assert pipeline.docstore is not None
    assert len(pipeline.docstore.docs) == 2


def test_save_load_pipeline_without_docstore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    documents = [
        Document(text="one", doc_id="1"),
        Document(text="two", doc_id="2"),
        Document(text="one", doc_id="1"),
    ]

    pipeline = IngestionPipeline(
        transformations=[
            SentenceSplitter(chunk_size=25, chunk_overlap=0),
        ],
    )

    nodes = pipeline.run(documents=documents)
    assert len(nodes) == 3
    assert pipeline.docstore is None

    # dedup will not catch the last node if the document store is not set
    nodes = pipeline.run(documents=[documents[-1]])
    assert len(nodes) == 1
    assert pipeline.docstore is None

    # test save/load
    pipeline.persist("./test_pipeline")

    pipeline2 = IngestionPipeline(
        transformations=[
            SentenceSplitter(chunk_size=25, chunk_overlap=0),
        ],
    )

    pipeline2.load("./test_pipeline")

    # dedup will not catch the last node if the document store is not set
    nodes = pipeline.run(documents=[documents[-1]])
    assert len(nodes) == 1
    assert pipeline.docstore is None


def test_pipeline_update_text_content() -> None:
    document1 = Document.example()
    document1.id_ = "1"

    pipeline = IngestionPipeline(
        transformations=[
            SentenceSplitter(chunk_size=25, chunk_overlap=0),
        ],
        docstore=SimpleDocumentStore(),
        docstore_strategy=DocstoreStrategy.DUPLICATES_ONLY,
    )

    nodes = pipeline.run(documents=[document1])
    assert len(nodes) == 19
    assert pipeline.docstore is not None
    assert len(pipeline.docstore.docs) == 1

    # adjust document content
    document1 = Document(text="test", doc_id="1")

    # run pipeline again
    nodes = pipeline.run(documents=[document1])

    assert len(nodes) == 1
    assert pipeline.docstore is not None
    assert len(pipeline.docstore.docs) == 1
    assert next(iter(pipeline.docstore.docs.values())).text == "test"  # type: ignore


def test_pipeline_update_metadata() -> None:
    """Test that IngestionPipeline updates document metadata, if it changed."""
    old_metadata = {"filename": "README.md", "category": "codebase"}
    document1 = Document.example()
    document1.metadata = old_metadata
    document1.id_ = "1"

    pipeline = IngestionPipeline(
        transformations=[
            SentenceSplitter(chunk_size=25, chunk_overlap=0),
        ],
        docstore=SimpleDocumentStore(),
        docstore_strategy=DocstoreStrategy.DUPLICATES_ONLY,
    )

    nodes = pipeline.run(documents=[document1])
    assert len(nodes) >= 1
    assert pipeline.docstore is not None
    assert len(pipeline.docstore.docs) == 1
    for node in nodes:
        assert node.metadata == old_metadata

    # adjust document metadata
    new_metadata = {"filename": "README.md", "category": "documentation"}
    document1.metadata = new_metadata

    # run pipeline again
    nodes_new = pipeline.run(documents=[document1])

    assert len(nodes_new) == len(nodes)
    assert pipeline.docstore is not None
    assert len(pipeline.docstore.docs) == 1
    assert next(iter(pipeline.docstore.docs.values())).metadata == new_metadata  # type: ignore
    for node in nodes_new:
        assert node.metadata == new_metadata


def test_pipeline_dedup_duplicates_only() -> None:
    documents = [
        Document(text="one", doc_id="1"),
        Document(text="two", doc_id="2"),
        Document(text="three", doc_id="3"),
    ]

    pipeline = IngestionPipeline(
        transformations=[
            SentenceSplitter(chunk_size=25, chunk_overlap=0),
        ],
        docstore=SimpleDocumentStore(),
        docstore_strategy=DocstoreStrategy.DUPLICATES_ONLY,
    )

    nodes = pipeline.run(documents=documents)
    assert len(nodes) == 3

    nodes = pipeline.run(documents=documents)
    assert len(nodes) == 0


def test_pipeline_dedup_within_single_batch() -> None:
    """
    `_handle_duplicates` should deduplicate nodes that share a hash
    within a single ingestion run, not just against the docstore.

    Documents with identical text and metadata produce identical
    `node.hash` values, so the set-based dedup must collapse them to one.
    """
    documents = [
        Document(text="same content", doc_id="a"),
        Document(text="same content", doc_id="b"),
        Document(text="same content", doc_id="c"),
        Document(text="unique content", doc_id="d"),
    ]
    pipeline = IngestionPipeline(
        transformations=[SentenceSplitter(chunk_size=25, chunk_overlap=0)],
        docstore=SimpleDocumentStore(),
        docstore_strategy=DocstoreStrategy.DUPLICATES_ONLY,
    )
    nodes = pipeline.run(documents=documents)

    hashes = {n.hash for n in nodes}
    assert len(nodes) == len(hashes), (
        "within-batch duplicates must be collapsed to one node per hash"
    )


def _nodes_sharing_ref_doc(
    ref_doc_id: str, count: int, id_prefix: str = "node"
) -> list[BaseNode]:
    nodes: list[BaseNode] = [
        TextNode(text=f"chunk {i}", id_=f"{id_prefix}-{i}") for i in range(count)
    ]
    for node in nodes:
        node.relationships[NodeRelationship.SOURCE] = RelatedNodeInfo(
            node_id=ref_doc_id
        )
    return nodes


def test_pipeline_upserts_keep_all_nodes_per_doc() -> None:
    """
    Regression test: with the UPSERTS strategy, every node belonging to the
    same source document must be ingested. `_handle_upserts` previously keyed a
    dict by `ref_doc_id` and overwrote earlier nodes, so only the last chunk of
    each document survived and the rest were silently dropped.
    """
    nodes = _nodes_sharing_ref_doc("source-doc", 5)
    pipeline = IngestionPipeline(
        transformations=[],
        docstore=SimpleDocumentStore(),
        vector_store=SimpleVectorStore(),
        docstore_strategy=DocstoreStrategy.UPSERTS,
    )

    result = pipeline.run(nodes=nodes)

    assert {n.id_ for n in result} == {n.id_ for n in nodes}, (
        "all nodes sharing a ref_doc_id must be kept, not collapsed to one"
    )


@pytest.mark.parametrize(
    "strategy", [DocstoreStrategy.UPSERTS, DocstoreStrategy.UPSERTS_AND_DELETE]
)
def test_pipeline_upserts_replace_chunks_by_ref_doc_id(
    strategy: DocstoreStrategy,
) -> None:
    pipeline = IngestionPipeline(
        transformations=[MockEmbedding(embed_dim=4)],
        docstore=SimpleDocumentStore(),
        vector_store=SimpleVectorStore(),
        docstore_strategy=strategy,
        disable_cache=True,
    )

    first_run = pipeline.run(
        nodes=_nodes_sharing_ref_doc("source-doc", 2, id_prefix="first")
    )
    unchanged_run = pipeline.run(
        nodes=_nodes_sharing_ref_doc("source-doc", 2, id_prefix="second")
    )
    changed_nodes = [
        TextNode(text=f"updated chunk {i}", id_=f"updated-node-{i}") for i in range(2)
    ]
    for node in changed_nodes:
        node.relationships[NodeRelationship.SOURCE] = RelatedNodeInfo(
            node_id="source-doc"
        )
    changed_run = pipeline.run(nodes=changed_nodes)

    assert len(first_run) == 2
    assert unchanged_run == []
    assert len(changed_run) == 2
    assert len(pipeline.vector_store.data.embedding_dict) == 2
    assert {node.get_content() for node in pipeline.docstore.docs.values()} == {
        "updated chunk 0",
        "updated chunk 1",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "strategy", [DocstoreStrategy.UPSERTS, DocstoreStrategy.UPSERTS_AND_DELETE]
)
async def test_async_pipeline_upserts_replace_chunks_by_ref_doc_id(
    strategy: DocstoreStrategy,
) -> None:
    pipeline = IngestionPipeline(
        transformations=[MockEmbedding(embed_dim=4)],
        docstore=SimpleDocumentStore(),
        vector_store=SimpleVectorStore(),
        docstore_strategy=strategy,
        disable_cache=True,
    )

    first_run = await pipeline.arun(
        nodes=_nodes_sharing_ref_doc("source-doc", 2, id_prefix="first")
    )
    unchanged_run = await pipeline.arun(
        nodes=_nodes_sharing_ref_doc("source-doc", 2, id_prefix="second")
    )
    changed_nodes = [
        TextNode(text=f"updated chunk {i}", id_=f"updated-node-{i}") for i in range(2)
    ]
    for node in changed_nodes:
        node.relationships[NodeRelationship.SOURCE] = RelatedNodeInfo(
            node_id="source-doc"
        )
    changed_run = await pipeline.arun(nodes=changed_nodes)

    assert len(first_run) == 2
    assert unchanged_run == []
    assert len(changed_run) == 2
    assert len(pipeline.vector_store.data.embedding_dict) == 2
    assert {node.get_content() for node in pipeline.docstore.docs.values()} == {
        "updated chunk 0",
        "updated chunk 1",
    }


def test_pipeline_upserts_and_delete_removes_missing_chunked_docs() -> None:
    pipeline = IngestionPipeline(
        transformations=[MockEmbedding(embed_dim=4)],
        docstore=SimpleDocumentStore(),
        vector_store=SimpleVectorStore(),
        docstore_strategy=DocstoreStrategy.UPSERTS_AND_DELETE,
        disable_cache=True,
    )

    pipeline.run(
        nodes=[
            *_nodes_sharing_ref_doc("source-1", 2, id_prefix="first-1"),
            *_nodes_sharing_ref_doc("source-2", 2, id_prefix="first-2"),
        ]
    )
    pipeline.run(nodes=_nodes_sharing_ref_doc("source-1", 2, id_prefix="second-1"))

    assert len(pipeline.vector_store.data.embedding_dict) == 2
    assert set(pipeline.docstore.docs) == {"first-1-0", "first-1-1"}
    assert pipeline.docstore.get_ref_doc_info("source-2") is None


@pytest.mark.asyncio
async def test_async_pipeline_upserts_and_delete_removes_missing_chunked_docs() -> None:
    pipeline = IngestionPipeline(
        transformations=[MockEmbedding(embed_dim=4)],
        docstore=SimpleDocumentStore(),
        vector_store=SimpleVectorStore(),
        docstore_strategy=DocstoreStrategy.UPSERTS_AND_DELETE,
        disable_cache=True,
    )

    await pipeline.arun(
        nodes=[
            *_nodes_sharing_ref_doc("source-1", 2, id_prefix="first-1"),
            *_nodes_sharing_ref_doc("source-2", 2, id_prefix="first-2"),
        ]
    )
    await pipeline.arun(
        nodes=_nodes_sharing_ref_doc("source-1", 2, id_prefix="second-1")
    )

    assert len(pipeline.vector_store.data.embedding_dict) == 2
    assert set(pipeline.docstore.docs) == {"first-1-0", "first-1-1"}
    assert pipeline.docstore.get_ref_doc_info("source-2") is None


@pytest.mark.skipif(cpu_count() < 2, reason="requires at least 2 CPUs")
def test_pipeline_parallel_cache_populated() -> None:
    num_workers = 2
    docs = [
        Document(text=f"Sample document {i}." * 20, doc_id=str(i)) for i in range(4)
    ]
    pipeline = IngestionPipeline(
        transformations=[SentenceSplitter(chunk_size=25, chunk_overlap=0)]
    )

    pipeline.run(documents=docs, num_workers=num_workers)

    cache_size = len(pipeline.cache.cache.get_all(collection=pipeline.cache.collection))
    assert cache_size == num_workers


@pytest.mark.skipif(cpu_count() < 2, reason="requires at least 2 CPUs")
def test_pipeline_parallel_cache_reused_on_second_run() -> None:
    num_workers = 2
    docs = [
        Document(text=f"Sample document {i}." * 20, doc_id=str(i)) for i in range(4)
    ]
    pipeline = IngestionPipeline(
        transformations=[SentenceSplitter(chunk_size=25, chunk_overlap=0)]
    )

    pipeline.run(documents=docs, num_workers=num_workers)
    first_size = len(pipeline.cache.cache.get_all(collection=pipeline.cache.collection))

    pipeline.run(documents=docs, num_workers=num_workers)
    second_size = len(
        pipeline.cache.cache.get_all(collection=pipeline.cache.collection)
    )

    assert first_size == num_workers
    assert second_size == first_size


def test_pipeline_parallel() -> None:
    document1 = Document.example()
    document1.id_ = "1"
    document2 = Document(text="One\n\n\nTwo\n\n\nThree.", doc_id="2")

    pipeline = IngestionPipeline(
        transformations=[
            SentenceSplitter(chunk_size=25, chunk_overlap=0),
        ],
        docstore=SimpleDocumentStore(),
        docstore_strategy=DocstoreStrategy.DUPLICATES_ONLY,
    )

    num_workers = min(2, cpu_count())
    nodes = pipeline.run(documents=[document1, document2], num_workers=num_workers)
    assert len(nodes) == 20
    assert pipeline.docstore is not None
    assert len(pipeline.docstore.docs) == 2


def test_pipeline_with_transform_error() -> None:
    class RaisingTransform(TransformComponent):
        def __call__(
            self, nodes: Sequence[BaseNode], **kwargs: Any
        ) -> Sequence[BaseNode]:
            raise RuntimeError

    document1 = Document.example()
    document1.id_ = "1"

    pipeline = IngestionPipeline(
        transformations=[
            SentenceSplitter(chunk_size=25, chunk_overlap=0),
            RaisingTransform(),
        ],
        docstore=SimpleDocumentStore(),
        docstore_strategy=DocstoreStrategy.DUPLICATES_ONLY,
    )

    with pytest.raises(RuntimeError):
        pipeline.run(documents=[document1])

    assert pipeline.docstore.get_node("1", raise_error=False) is None


@pytest.mark.asyncio
async def test_arun_pipeline() -> None:
    pipeline = IngestionPipeline(
        readers=[
            ReaderConfig(
                reader=StringIterableReader(),
                reader_kwargs={"texts": ["This is a test."]},
            )
        ],
        documents=[Document.example()],
        transformations=[
            SentenceSplitter(),
            KeywordExtractor(llm=MockLLM()),
        ],
    )

    nodes = await pipeline.arun()

    assert len(nodes) == 2
    assert len(nodes[0].metadata) > 0


@pytest.mark.asyncio
async def test_arun_pipeline_with_ref_doc_id():
    documents = [
        Document(text="one", doc_id="1"),
    ]
    pipeline = IngestionPipeline(
        documents=documents,
        transformations=[
            MarkdownElementNodeParser(),
            SentenceSplitter(),
            MockEmbedding(embed_dim=8),
        ],
    )

    nodes = await pipeline.arun()

    assert len(nodes) == 1
    assert nodes[0].ref_doc_id == "1"


@pytest.mark.asyncio
async def test_async_pipeline_update_text_content() -> None:
    document1 = Document.example()
    document1.id_ = "1"

    pipeline = IngestionPipeline(
        transformations=[
            SentenceSplitter(chunk_size=25, chunk_overlap=0),
        ],
        docstore=SimpleDocumentStore(),
        docstore_strategy=DocstoreStrategy.DUPLICATES_ONLY,
    )

    nodes = await pipeline.arun(documents=[document1])
    assert len(nodes) == 19
    assert pipeline.docstore is not None
    assert len(pipeline.docstore.docs) == 1

    # adjust document content
    document1 = Document(text="test", doc_id="1")

    # run pipeline again
    nodes = pipeline.run(documents=[document1])

    assert len(nodes) == 1
    assert pipeline.docstore is not None
    assert len(pipeline.docstore.docs) == 1
    assert next(iter(pipeline.docstore.docs.values())).text == "test"  # type: ignore


@pytest.mark.asyncio
async def test_async_pipeline_update_metadata() -> None:
    """Test that IngestionPipeline updates document metadata, if it changed."""
    old_metadata = {"filename": "README.md", "category": "codebase"}
    document1 = Document.example()
    document1.metadata = old_metadata
    document1.id_ = "1"

    pipeline = IngestionPipeline(
        transformations=[
            SentenceSplitter(chunk_size=25, chunk_overlap=0),
        ],
        docstore=SimpleDocumentStore(),
        docstore_strategy=DocstoreStrategy.DUPLICATES_ONLY,
    )

    nodes = await pipeline.arun(documents=[document1])
    assert len(nodes) >= 1
    assert pipeline.docstore is not None
    assert len(pipeline.docstore.docs) == 1
    for node in nodes:
        assert node.metadata == old_metadata

    # adjust document metadata
    new_metadata = {"filename": "README.md", "category": "documentation"}
    document1.metadata = new_metadata

    # run pipeline again
    nodes_new = pipeline.run(documents=[document1])

    assert len(nodes_new) == len(nodes)
    assert pipeline.docstore is not None
    assert len(pipeline.docstore.docs) == 1
    assert next(iter(pipeline.docstore.docs.values())).metadata == new_metadata  # type: ignore
    for node in nodes_new:
        assert node.metadata == new_metadata


@pytest.mark.asyncio
async def test_async_pipeline_dedup_duplicates_only() -> None:
    documents = [
        Document(text="one", doc_id="1"),
        Document(text="two", doc_id="2"),
        Document(text="three", doc_id="3"),
    ]

    pipeline = IngestionPipeline(
        transformations=[
            SentenceSplitter(chunk_size=25, chunk_overlap=0),
        ],
        docstore=SimpleDocumentStore(),
        docstore_strategy=DocstoreStrategy.DUPLICATES_ONLY,
    )

    nodes = await pipeline.arun(documents=documents)
    assert len(nodes) == 3

    nodes = await pipeline.arun(documents=documents)
    assert len(nodes) == 0


@pytest.mark.asyncio
async def test_async_pipeline_upserts_keep_all_nodes_per_doc() -> None:
    """Async counterpart of ``test_pipeline_upserts_keep_all_nodes_per_doc``."""
    nodes = _nodes_sharing_ref_doc("source-doc", 5)
    pipeline = IngestionPipeline(
        transformations=[],
        docstore=SimpleDocumentStore(),
        vector_store=SimpleVectorStore(),
        docstore_strategy=DocstoreStrategy.UPSERTS,
    )

    result = await pipeline.arun(nodes=nodes)

    assert {n.id_ for n in result} == {n.id_ for n in nodes}, (
        "all nodes sharing a ref_doc_id must be kept, not collapsed to one"
    )


@pytest.mark.asyncio
@pytest.mark.skipif(cpu_count() < 2, reason="requires at least 2 CPUs")
async def test_async_pipeline_parallel_cache_populated() -> None:
    num_workers = 2
    docs = [
        Document(text=f"Sample document {i}." * 20, doc_id=str(i)) for i in range(4)
    ]
    pipeline = IngestionPipeline(
        transformations=[SentenceSplitter(chunk_size=25, chunk_overlap=0)]
    )

    await pipeline.arun(documents=docs, num_workers=num_workers)

    cache_size = len(pipeline.cache.cache.get_all(collection=pipeline.cache.collection))
    assert cache_size == num_workers


@pytest.mark.asyncio
@pytest.mark.skipif(cpu_count() < 2, reason="requires at least 2 CPUs")
async def test_async_pipeline_parallel_cache_reused_on_second_run() -> None:
    num_workers = 2
    docs = [
        Document(text=f"Sample document {i}." * 20, doc_id=str(i)) for i in range(4)
    ]
    pipeline = IngestionPipeline(
        transformations=[SentenceSplitter(chunk_size=25, chunk_overlap=0)]
    )

    await pipeline.arun(documents=docs, num_workers=num_workers)
    first_size = len(pipeline.cache.cache.get_all(collection=pipeline.cache.collection))

    await pipeline.arun(documents=docs, num_workers=num_workers)
    second_size = len(
        pipeline.cache.cache.get_all(collection=pipeline.cache.collection)
    )

    assert first_size == num_workers
    assert second_size == first_size


@pytest.mark.asyncio
async def test_async_pipeline_parallel() -> None:
    document1 = Document.example()
    document1.id_ = "1"
    document2 = Document(text="One\n\n\nTwo\n\n\nThree.", doc_id="2")

    pipeline = IngestionPipeline(
        transformations=[
            SentenceSplitter(chunk_size=25, chunk_overlap=0),
        ],
        docstore=SimpleDocumentStore(),
        docstore_strategy=DocstoreStrategy.DUPLICATES_ONLY,
    )

    num_workers = min(2, cpu_count())
    nodes = await pipeline.arun(
        documents=[document1, document2], num_workers=num_workers
    )
    assert len(nodes) == 20
    assert pipeline.docstore is not None
    assert len(pipeline.docstore.docs) == 2


@pytest.mark.asyncio
async def test_async_pipeline_with_transform_error() -> None:
    class RaisingTransform(TransformComponent):
        def __call__(
            self, nodes: Sequence[BaseNode], **kwargs: Any
        ) -> Sequence[BaseNode]:
            raise RuntimeError

    document1 = Document.example()
    document1.id_ = "1"

    pipeline = IngestionPipeline(
        transformations=[
            SentenceSplitter(chunk_size=25, chunk_overlap=0),
            RaisingTransform(),
        ],
        docstore=SimpleDocumentStore(),
        docstore_strategy=DocstoreStrategy.DUPLICATES_ONLY,
    )

    with pytest.raises(RuntimeError):
        await pipeline.arun(documents=[document1])

    assert pipeline.docstore.get_node("1", raise_error=False) is None


def test_docstore_strategy_not_mutated_on_run_without_vector_store() -> None:
    for strategy in (DocstoreStrategy.UPSERTS, DocstoreStrategy.UPSERTS_AND_DELETE):
        pipeline = IngestionPipeline(
            transformations=[],
            docstore=SimpleDocumentStore(),
            docstore_strategy=strategy,
        )
        with pytest.warns(UserWarning, match="requires a vector store"):
            pipeline.run(documents=[Document.example()])

        assert pipeline.docstore_strategy is strategy


@pytest.mark.asyncio
async def test_docstore_strategy_not_mutated_on_arun_without_vector_store() -> None:
    for strategy in (DocstoreStrategy.UPSERTS, DocstoreStrategy.UPSERTS_AND_DELETE):
        pipeline = IngestionPipeline(
            transformations=[],
            docstore=SimpleDocumentStore(),
            docstore_strategy=strategy,
        )
        with pytest.warns(UserWarning, match="requires a vector store"):
            await pipeline.arun(documents=[Document.example()])

        assert pipeline.docstore_strategy is strategy

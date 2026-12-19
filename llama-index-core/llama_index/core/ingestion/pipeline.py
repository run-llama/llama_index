import asyncio
import logging
import multiprocessing
import os
import re
import warnings
from concurrent.futures import ProcessPoolExecutor
from enum import Enum
from functools import partial
from hashlib import sha256
from itertools import repeat
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Sequence, Set, Tuple, Union

from fsspec import AbstractFileSystem

from llama_index.core.constants import (
    DEFAULT_PIPELINE_NAME,
    DEFAULT_PROJECT_NAME,
)
from llama_index.core.bridge.pydantic import BaseModel, Field, ConfigDict
from llama_index.core.ingestion.cache import DEFAULT_CACHE_NAME, IngestionCache
from llama_index.core.instrumentation import get_dispatcher
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.readers.base import ReaderConfig
from llama_index.core.schema import (
    BaseNode,
    Document,
    MetadataMode,
    TransformComponent,
)
from llama_index.core.settings import Settings
from llama_index.core.storage.docstore import (
    BaseDocumentStore,
    SimpleDocumentStore,
)
from llama_index.core.storage.docstore.types import RefDocInfo
from llama_index.core.storage.kvstore.types import MutableMappingKVStore
from llama_index.core.storage.storage_context import DOCSTORE_FNAME
from llama_index.core.utils import concat_dirs, get_tqdm_iterable
from llama_index.core.vector_stores.types import BasePydanticVectorStore

dispatcher = get_dispatcher(__name__)
logger = logging.getLogger(__name__)


def remove_unstable_values(s: str) -> str:
    """
    Remove unstable key/value pairs.

    Examples include:
    - <__main__.Test object at 0x7fb9f3793f50>
    - <function test_fn at 0x7fb9f37a8900>
    """
    pattern = r"<[\w\s_\. ]+ at 0x[a-z0-9]+>"
    return re.sub(pattern, "", s)


def get_transformation_hash(
    nodes: Sequence[BaseNode], transformation: TransformComponent
) -> str:
    """Get the hash of a transformation."""
    nodes_str = "".join(
        [str(node.get_content(metadata_mode=MetadataMode.ALL)) for node in nodes]
    )

    transformation_dict = transformation.to_dict()
    transform_string = remove_unstable_values(str(transformation_dict))

    return sha256((nodes_str + transform_string).encode("utf-8")).hexdigest()


def run_transformations(
    nodes: Sequence[BaseNode],
    transformations: Sequence[TransformComponent],
    in_place: bool = True,
    cache: Optional[IngestionCache] = None,
    cache_collection: Optional[str] = None,
    show_progress: bool = False,
    **kwargs: Any,
) -> Sequence[BaseNode]:
    """
    Run a series of transformations on a set of nodes.

    Args:
        nodes: The nodes to transform.
        transformations: The transformations to apply to the nodes.
        show_progress: Whether to show progress bar for transformations.

    Returns:
        The transformed nodes.

    """
    if not in_place:
        nodes = list(nodes)

    transformations_with_progress = get_tqdm_iterable(
        transformations, show_progress, "Applying transformations"
    )

    for transform in transformations_with_progress:
        if cache is not None:
            hash = get_transformation_hash(nodes, transform)
            cached_nodes = cache.get(hash, collection=cache_collection)
            if cached_nodes is not None:
                nodes = cached_nodes
            else:
                nodes = transform(nodes, **kwargs)
                cache.put(hash, nodes, collection=cache_collection)
        else:
            nodes = transform(nodes, **kwargs)

    return nodes


async def arun_transformations(
    nodes: Sequence[BaseNode],
    transformations: Sequence[TransformComponent],
    in_place: bool = True,
    cache: Optional[IngestionCache] = None,
    cache_collection: Optional[str] = None,
    show_progress: bool = False,
    **kwargs: Any,
) -> Sequence[BaseNode]:
    """
    Run a series of transformations on a set of nodes.

    Args:
        nodes: The nodes to transform.
        transformations: The transformations to apply to the nodes.
        show_progress: Whether to show progress bar for transformations.

    Returns:
        The transformed nodes.

    """
    if not in_place:
        nodes = list(nodes)

    transformations_with_progress = get_tqdm_iterable(
        transformations, show_progress, "Applying transformations"
    )

    for transform in transformations_with_progress:
        if cache is not None:
            hash = get_transformation_hash(nodes, transform)

            cached_nodes = cache.get(hash, collection=cache_collection)
            if cached_nodes is not None:
                nodes = cached_nodes
            else:
                nodes = await transform.acall(nodes, **kwargs)
                cache.put(hash, nodes, collection=cache_collection)
        else:
            nodes = await transform.acall(nodes, **kwargs)

    return nodes


def arun_transformations_wrapper(
    nodes: Sequence[BaseNode],
    transformations: Sequence[TransformComponent],
    in_place: bool = True,
    cache: Optional[IngestionCache] = None,
    cache_collection: Optional[str] = None,
    **kwargs: Any,
) -> Sequence[BaseNode]:
    """
    Wrapper for async run_transformation. To be used in loop.run_in_executor
    within a ProcessPoolExecutor.
    """
    loop = asyncio.new_event_loop()
    nodes = loop.run_until_complete(
        arun_transformations(
            nodes=nodes,
            transformations=transformations,
            in_place=in_place,
            cache=cache,
            cache_collection=cache_collection,
            **kwargs,
        )
    )
    loop.close()
    return nodes


def _run_transformations_worker(
    nodes: Sequence[BaseNode],
    transformations: Sequence[TransformComponent],
    in_place: bool = True,
    cache: Optional[IngestionCache] = None,
    cache_collection: Optional[str] = None,
) -> tuple:
    """
    Multiprocessing worker for run_transformations.

    Returns (nodes, cache_entries) so the parent can merge cache writes
    back after all workers finish. Only in-memory backends are merged.
    External backends write through to shared storage and need no merge.
    """
    result_nodes = run_transformations(
        nodes,
        transformations,
        in_place=in_place,
        cache=cache,
        cache_collection=cache_collection,
    )
    cache_entries = {}
    if cache is not None and isinstance(cache.cache, MutableMappingKVStore):
        collection = cache_collection or cache.collection
        cache_entries = cache.cache.get_all(collection=collection)
    return list(result_nodes), cache_entries


def _arun_transformations_worker(
    nodes: Sequence[BaseNode],
    transformations: Sequence[TransformComponent],
    in_place: bool = True,
    cache: Optional[IngestionCache] = None,
    cache_collection: Optional[str] = None,
) -> tuple:
    """
    ProcessPoolExecutor worker for arun_transformations.

    Returns (nodes, cache_entries) so the parent can merge cache writes
    back after all workers finish. Only in-memory backends are merged.
    External backends write through to shared storage and need no merge.
    """
    result_nodes = arun_transformations_wrapper(
        nodes,
        transformations,
        in_place=in_place,
        cache=cache,
        cache_collection=cache_collection,
    )
    cache_entries = {}
    if cache is not None and isinstance(cache.cache, MutableMappingKVStore):
        collection = cache_collection or cache.collection
        cache_entries = cache.cache.get_all(collection=collection)
    return list(result_nodes), cache_entries


def _get_doc_hashes(nodes: Sequence[BaseNode]) -> Dict[str, str]:
    """
    Get one hash per source document, keyed by ``ref_doc_id``.

    Chunks of one document are combined into one hash. Nodes without a
    ``ref_doc_id`` are documents themselves.
    """
    doc_hashes: Dict[str, str] = {}
    chunk_hashes: Dict[str, List[str]] = {}
    for node in nodes:
        if node.ref_doc_id:
            chunk_hashes.setdefault(node.ref_doc_id, []).append(node.hash)
        else:
            doc_hashes[node.id_] = node.hash

    for ref_doc_id, hashes in chunk_hashes.items():
        combined = "".join(sorted(hashes))
        doc_hashes[ref_doc_id] = sha256(combined.encode()).hexdigest()

    return doc_hashes


def _plan_document_upserts(
    doc_hashes: Dict[str, str],
    existing_hashes: Dict[str, Optional[str]],
    ref_doc_infos: Dict[str, Optional[RefDocInfo]],
) -> Tuple[Set[str], Set[str], Set[str]]:
    """
    Decide what a document-level upsert does, without touching any store.

    Returns the ids to ingest, the ids whose stored chunks must be deleted
    first, and the doc and node ids that ``UPSERTS_AND_DELETE`` must keep.
    """
    to_ingest: Set[str] = set()
    to_replace: Set[str] = set()
    to_keep: Set[str] = set(doc_hashes)
    for doc_id, doc_hash in doc_hashes.items():
        info = ref_doc_infos.get(doc_id)
        if info is not None:
            to_keep.update(info.node_ids)
        if existing_hashes.get(doc_id) == doc_hash:
            continue  # unchanged
        to_ingest.add(doc_id)
        # chunks can be stored without a document hash (e.g. older stores)
        if existing_hashes.get(doc_id) or info is not None:
            to_replace.add(doc_id)
    return to_ingest, to_replace, to_keep


class DocstoreStrategy(str, Enum):
    """
    Document de-duplication de-deduplication strategies work by comparing the hashes or ids stored in the document store.
       They require a document store to be set which must be persisted across pipeline runs.

    Attributes:
        UPSERTS:
            ('upserts') Use upserts to handle duplicates. Checks if the a document is already in the doc store based on its id. If it is not, or if the hash of the document is updated, it will update the document in the doc store and run the transformations.
        DUPLICATES_ONLY:
            ('duplicates_only') Only handle duplicates. Checks if the hash of a document is already in the doc store. Only then it will add the document to the doc store and run the transformations
        UPSERTS_AND_DELETE:
            ('upserts_and_delete') Use upserts and delete to handle duplicates. Like the upsert strategy but it will also delete non-existing documents from the doc store

    """

    UPSERTS = "upserts"
    DUPLICATES_ONLY = "duplicates_only"
    UPSERTS_AND_DELETE = "upserts_and_delete"


class IngestionPipeline(BaseModel):
    """
    An ingestion pipeline that can be applied to data.

    Args:
        name (str, optional):
            Unique name of the ingestion pipeline. Defaults to DEFAULT_PIPELINE_NAME.
        project_name (str, optional):
            Unique name of the project. Defaults to DEFAULT_PROJECT_NAME.
        transformations (List[TransformComponent], optional):
            Transformations to apply to the data. Defaults to None.
        documents (Optional[Sequence[Document]], optional):
            Documents to ingest. Defaults to None.
        readers (Optional[List[ReaderConfig]], optional):
            Reader to use to read the data. Defaults to None.
        vector_store (Optional[BasePydanticVectorStore], optional):
            Vector store to use to store the data. Defaults to None.
        cache (Optional[IngestionCache], optional):
            Cache to use to store the data. Defaults to None.
        docstore (Optional[BaseDocumentStore], optional):
            Document store to use for de-duping with a vector store. Defaults to None.
        docstore_strategy (DocstoreStrategy, optional):
            Document de-dup strategy. Defaults to DocstoreStrategy.UPSERTS.
        upsert_by_ref_doc (bool, optional):
            With an upsert strategy, compare and replace chunk nodes as whole
            source documents (grouped by ``ref_doc_id``) instead of node by
            node. Needed when input nodes are already chunked, since re-split
            chunks get new ids and never match by id. Each run must then
            include every chunk of each document it contains: a document whose
            chunks are split across runs is replaced by the last run's chunks.
            Defaults to False.
        disable_cache (bool, optional):
            Disable the cache. Defaults to False.
        base_url (str, optional):
            Base URL for the LlamaCloud API. Defaults to DEFAULT_BASE_URL.
        app_url (str, optional):
            Base URL for the LlamaCloud app. Defaults to DEFAULT_APP_URL.
        api_key (Optional[str], optional):
            LlamaCloud API key. Defaults to None.

    Examples:
        ```python
        from llama_index.core.ingestion import IngestionPipeline
        from llama_index.core.node_parser import SentenceSplitter
        from llama_index.embeddings.openai import OpenAIEmbedding

        pipeline = IngestionPipeline(
            transformations=[
                SentenceSplitter(chunk_size=512, chunk_overlap=20),
                OpenAIEmbedding(),
            ],
        )

        nodes = pipeline.run(documents=documents)
        ```

    """

    model_config = ConfigDict(arbitrary_types_allowed=True)
    name: str = Field(
        default=DEFAULT_PIPELINE_NAME,
        description="Unique name of the ingestion pipeline",
    )
    project_name: str = Field(
        default=DEFAULT_PROJECT_NAME, description="Unique name of the project"
    )

    transformations: List[TransformComponent] = Field(
        description="Transformations to apply to the data"
    )

    documents: Optional[Sequence[Document]] = Field(description="Documents to ingest")
    readers: Optional[List[ReaderConfig]] = Field(
        description="Reader to use to read the data"
    )
    vector_store: Optional[BasePydanticVectorStore] = Field(
        description="Vector store to use to store the data"
    )
    cache: IngestionCache = Field(
        default_factory=IngestionCache,
        description="Cache to use to store the data",
    )
    docstore: Optional[BaseDocumentStore] = Field(
        default=None,
        description="Document store to use for de-duping with a vector store.",
    )
    docstore_strategy: DocstoreStrategy = Field(
        default=DocstoreStrategy.UPSERTS, description="Document de-dup strategy."
    )
    upsert_by_ref_doc: bool = Field(
        default=False,
        description="Upsert chunk nodes as whole documents, grouped by ref_doc_id.",
    )
    disable_cache: bool = Field(default=False, description="Disable the cache")

    def __init__(
        self,
        name: str = DEFAULT_PIPELINE_NAME,
        project_name: str = DEFAULT_PROJECT_NAME,
        transformations: Optional[List[TransformComponent]] = None,
        readers: Optional[List[ReaderConfig]] = None,
        documents: Optional[Sequence[Document]] = None,
        vector_store: Optional[BasePydanticVectorStore] = None,
        cache: Optional[IngestionCache] = None,
        docstore: Optional[BaseDocumentStore] = None,
        docstore_strategy: DocstoreStrategy = DocstoreStrategy.UPSERTS,
        disable_cache: bool = False,
        upsert_by_ref_doc: bool = False,
    ) -> None:
        if transformations is None:
            transformations = self._get_default_transformations()

        super().__init__(
            name=name,
            project_name=project_name,
            transformations=transformations,
            readers=readers,
            documents=documents,
            vector_store=vector_store,
            cache=cache or IngestionCache(),
            docstore=docstore,
            docstore_strategy=docstore_strategy,
            disable_cache=disable_cache,
            upsert_by_ref_doc=upsert_by_ref_doc,
        )

    def persist(
        self,
        persist_dir: str = "./pipeline_storage",
        fs: Optional[AbstractFileSystem] = None,
        cache_name: str = DEFAULT_CACHE_NAME,
        docstore_name: str = DOCSTORE_FNAME,
    ) -> None:
        """Persist the pipeline to disk."""
        if fs is not None:
            persist_dir = str(persist_dir)  # NOTE: doesn't support Windows here
            docstore_path = concat_dirs(persist_dir, docstore_name)
            cache_path = concat_dirs(persist_dir, cache_name)

        else:
            persist_path = Path(persist_dir)
            docstore_path = str(persist_path / docstore_name)
            cache_path = str(persist_path / cache_name)

        self.cache.persist(cache_path, fs=fs)
        if self.docstore is not None:
            self.docstore.persist(docstore_path, fs=fs)

    def load(
        self,
        persist_dir: str = "./pipeline_storage",
        fs: Optional[AbstractFileSystem] = None,
        cache_name: str = DEFAULT_CACHE_NAME,
        docstore_name: str = DOCSTORE_FNAME,
    ) -> None:
        """Load the pipeline from disk."""
        if fs is not None:
            self.cache = IngestionCache.from_persist_path(
                concat_dirs(persist_dir, cache_name), fs=fs
            )
            persist_docstore_path = concat_dirs(persist_dir, docstore_name)
            if fs.exists(persist_docstore_path):
                self.docstore = SimpleDocumentStore.from_persist_path(
                    concat_dirs(persist_dir, docstore_name), fs=fs
                )
        else:
            self.cache = IngestionCache.from_persist_path(
                str(Path(persist_dir) / cache_name)
            )
            persist_docstore_path = str(Path(persist_dir) / docstore_name)
            if os.path.exists(persist_docstore_path):
                self.docstore = SimpleDocumentStore.from_persist_path(
                    str(Path(persist_dir) / docstore_name)
                )

    def _get_default_transformations(self) -> List[TransformComponent]:
        return [
            SentenceSplitter(),
            Settings.embed_model,
        ]

    def _prepare_inputs(
        self,
        documents: Optional[Sequence[Document]],
        nodes: Optional[Sequence[BaseNode]],
    ) -> Sequence[BaseNode]:
        input_nodes: Sequence[BaseNode] = []

        if documents is not None:
            input_nodes += documents  # type: ignore

        if nodes is not None:
            input_nodes += nodes  # type: ignore

        if self.documents is not None:
            input_nodes += self.documents  # type: ignore

        if self.readers is not None:
            for reader in self.readers:
                input_nodes += reader.read()  # type: ignore

        return input_nodes

    def _handle_duplicates(
        self,
        nodes: Sequence[BaseNode],
    ) -> Sequence[BaseNode]:
        """Handle docstore duplicates by checking all hashes."""
        assert self.docstore is not None

        existing_hashes = self.docstore.get_all_document_hashes()
        current_hashes: set[str] = set()
        nodes_to_run = []
        for node in nodes:
            if node.hash not in existing_hashes and node.hash not in current_hashes:
                self.docstore.set_document_hash(node.id_, node.hash)
                nodes_to_run.append(node)
                current_hashes.add(node.hash)

        return nodes_to_run

    def _handle_upserts(
        self,
        nodes: Sequence[BaseNode],
    ) -> Sequence[BaseNode]:
        """Handle docstore upserts by checking hashes and ids."""
        assert self.docstore is not None
        if self.upsert_by_ref_doc:
            return self._handle_ref_doc_upserts(nodes)

        doc_ids_from_nodes = set()
        deduped_nodes_to_run = []
        for node in nodes:
            ref_doc_id = node.ref_doc_id if node.ref_doc_id else node.id_
            doc_ids_from_nodes.add(ref_doc_id)
            existing_hash = self.docstore.get_document_hash(ref_doc_id)
            if not existing_hash:
                # document doesn't exist, so add it
                deduped_nodes_to_run.append(node)
            elif existing_hash and existing_hash != node.hash:
                self.docstore.delete_ref_doc(ref_doc_id, raise_error=False)

                if self.vector_store is not None:
                    self.vector_store.delete(ref_doc_id)

                deduped_nodes_to_run.append(node)
            else:
                continue  # document exists and is unchanged, so skip it

        if self.docstore_strategy == DocstoreStrategy.UPSERTS_AND_DELETE:
            # Identify missing docs and delete them from docstore and vector store
            existing_doc_ids_before = set(
                self.docstore.get_all_document_hashes().values()
            )
            doc_ids_to_delete = existing_doc_ids_before - doc_ids_from_nodes
            for ref_doc_id in doc_ids_to_delete:
                self.docstore.delete_document(ref_doc_id)

                if self.vector_store is not None:
                    self.vector_store.delete(ref_doc_id)

        return deduped_nodes_to_run

    def _handle_ref_doc_upserts(self, nodes: Sequence[BaseNode]) -> Sequence[BaseNode]:
        """Upsert nodes as whole source documents, grouped by ``ref_doc_id``."""
        assert self.docstore is not None

        doc_hashes = _get_doc_hashes(nodes)
        to_ingest, to_replace, to_keep = _plan_document_upserts(
            doc_hashes,
            {doc_id: self.docstore.get_document_hash(doc_id) for doc_id in doc_hashes},
            {doc_id: self.docstore.get_ref_doc_info(doc_id) for doc_id in doc_hashes},
        )

        for ref_doc_id in to_replace:
            self.docstore.delete_ref_doc(ref_doc_id, raise_error=False)
            if self.vector_store is not None:
                self.vector_store.delete(ref_doc_id)

        if self.docstore_strategy == DocstoreStrategy.UPSERTS_AND_DELETE:
            existing_doc_ids = set(self.docstore.get_all_document_hashes().values())
            for ref_doc_id in existing_doc_ids - to_keep:
                self.docstore.delete_ref_doc(ref_doc_id, raise_error=False)
                self.docstore.delete_document(ref_doc_id, raise_error=False)
                if self.vector_store is not None:
                    self.vector_store.delete(ref_doc_id)

        return [n for n in nodes if (n.ref_doc_id or n.id_) in to_ingest]

    @staticmethod
    def _node_batcher(
        num_batches: int, nodes: Union[Sequence[BaseNode], List[Document]]
    ) -> Generator[Union[Sequence[BaseNode], List[Document]], Any, Any]:
        """Yield successive n-sized chunks from lst."""
        batch_size = max(1, int(len(nodes) / num_batches))
        for i in range(0, len(nodes), batch_size):
            yield nodes[i : i + batch_size]

    def _update_docstore(
        self,
        nodes: Sequence[BaseNode],
        effective_strategy: DocstoreStrategy,
        store_doc_text: bool = True,
    ) -> None:
        """Update the document store with the given nodes."""
        assert self.docstore is not None

        if effective_strategy in (
            DocstoreStrategy.UPSERTS,
            DocstoreStrategy.UPSERTS_AND_DELETE,
        ):
            self.docstore.set_document_hashes(
                _get_doc_hashes(nodes)
                if self.upsert_by_ref_doc
                else {n.id_: n.hash for n in nodes}
            )
            self.docstore.add_documents(nodes, store_text=store_doc_text)
        elif effective_strategy == DocstoreStrategy.DUPLICATES_ONLY:
            self.docstore.add_documents(nodes, store_text=store_doc_text)
        else:
            raise ValueError(f"Invalid docstore strategy: {effective_strategy}")

    @dispatcher.span
    def run(
        self,
        show_progress: bool = False,
        documents: Optional[List[Document]] = None,
        nodes: Optional[Sequence[BaseNode]] = None,
        cache_collection: Optional[str] = None,
        in_place: bool = True,
        store_doc_text: bool = True,
        num_workers: Optional[int] = None,
        **kwargs: Any,
    ) -> Sequence[BaseNode]:
        """
        Run a series of transformations on a set of nodes.

        If a vector store is provided, nodes with embeddings will be added to the vector store.

        If a vector store + docstore are provided, the docstore will be used to de-duplicate documents.

        Args:
            show_progress (bool, optional): Shows execution progress bar(s). Defaults to False.
            documents (Optional[List[Document]], optional): Set of documents to be transformed. Defaults to None.
            nodes (Optional[Sequence[BaseNode]], optional): Set of nodes to be transformed. Defaults to None.
            cache_collection (Optional[str], optional): Cache for transformations. Defaults to None.
            in_place (bool, optional): Whether transformations creates a new list for transformed nodes or modifies the
                array passed to `run_transformations`. Defaults to True.
            store_doc_text (bool, optional): Whether to store the document texts. Defaults to True.
            num_workers (Optional[int], optional): The number of parallel processes to use.
                If set to None, then sequential compute is used. Defaults to None.

        Returns:
            Sequence[BaseNode]: The set of transformed Nodes/Documents

        """
        input_nodes = self._prepare_inputs(documents, nodes)

        effective_strategy = self.docstore_strategy
        if (
            self.docstore is not None
            and self.vector_store is None
            and self.docstore_strategy
            in (DocstoreStrategy.UPSERTS, DocstoreStrategy.UPSERTS_AND_DELETE)
        ):
            warnings.warn(
                f"docstore_strategy='{self.docstore_strategy.value}' requires a vector store "
                "to apply upsert/delete semantics; falling back to 'duplicates_only' for this run. "
                "pipeline.docstore_strategy is unchanged.",
                UserWarning,
                stacklevel=3,
            )
            effective_strategy = DocstoreStrategy.DUPLICATES_ONLY

        # check if we need to dedup
        if self.docstore is not None and self.vector_store is not None:
            if effective_strategy in (
                DocstoreStrategy.UPSERTS,
                DocstoreStrategy.UPSERTS_AND_DELETE,
            ):
                nodes_to_run = self._handle_upserts(input_nodes)
            elif effective_strategy == DocstoreStrategy.DUPLICATES_ONLY:
                nodes_to_run = self._handle_duplicates(input_nodes)
            else:
                raise ValueError(f"Invalid docstore strategy: {effective_strategy}")
        elif self.docstore is not None and self.vector_store is None:
            nodes_to_run = self._handle_duplicates(input_nodes)
        else:
            nodes_to_run = input_nodes

        if num_workers and num_workers > 1:
            num_cpus = multiprocessing.cpu_count()
            if num_workers > num_cpus:
                warnings.warn(
                    "Specified num_workers exceed number of CPUs in the system. "
                    "Setting `num_workers` down to the maximum CPU count.",
                    stacklevel=2,
                )
                num_workers = num_cpus

            with multiprocessing.get_context("spawn").Pool(num_workers) as p:
                node_batches = self._node_batcher(
                    num_batches=num_workers, nodes=nodes_to_run
                )
                worker_results = p.starmap(
                    _run_transformations_worker,
                    zip(
                        node_batches,
                        repeat(self.transformations),
                        repeat(in_place),
                        repeat(self.cache if not self.disable_cache else None),
                        repeat(cache_collection),
                    ),
                )
                nodes = []
                for result_nodes, cache_entries in worker_results:
                    nodes.extend(result_nodes)
                    if cache_entries:
                        collection = cache_collection or self.cache.collection
                        for key, val in cache_entries.items():
                            self.cache.cache.put(key, val, collection=collection)
        else:
            nodes = run_transformations(
                nodes_to_run,
                self.transformations,
                show_progress=show_progress,
                cache=self.cache if not self.disable_cache else None,
                cache_collection=cache_collection,
                in_place=in_place,
                **kwargs,
            )

        nodes = nodes or []

        if self.vector_store is not None:
            nodes_with_embeddings = [n for n in nodes if n.embedding is not None]
            if nodes_with_embeddings:
                self.vector_store.add(nodes_with_embeddings)

        if self.docstore is not None:
            self._update_docstore(
                nodes_to_run,
                effective_strategy=effective_strategy,
                store_doc_text=store_doc_text,
            )

        return nodes

    # ------ async methods ------
    async def _aupdate_docstore(
        self,
        nodes: Sequence[BaseNode],
        effective_strategy: DocstoreStrategy,
        store_doc_text: bool = True,
    ) -> None:
        """Update the document store with the given nodes."""
        assert self.docstore is not None

        if effective_strategy in (
            DocstoreStrategy.UPSERTS,
            DocstoreStrategy.UPSERTS_AND_DELETE,
        ):
            await self.docstore.aset_document_hashes(
                _get_doc_hashes(nodes)
                if self.upsert_by_ref_doc
                else {n.id_: n.hash for n in nodes}
            )
            await self.docstore.async_add_documents(nodes, store_text=store_doc_text)
        elif effective_strategy == DocstoreStrategy.DUPLICATES_ONLY:
            await self.docstore.async_add_documents(nodes, store_text=store_doc_text)
        else:
            raise ValueError(f"Invalid docstore strategy: {effective_strategy}")

    async def _ahandle_duplicates(
        self,
        nodes: Sequence[BaseNode],
        store_doc_text: bool = True,
    ) -> Sequence[BaseNode]:
        """Handle docstore duplicates by checking all hashes."""
        assert self.docstore is not None

        existing_hashes = await self.docstore.aget_all_document_hashes()
        current_hashes: set[str] = set()
        nodes_to_run = []
        for node in nodes:
            if node.hash not in existing_hashes and node.hash not in current_hashes:
                await self.docstore.aset_document_hash(node.id_, node.hash)
                nodes_to_run.append(node)
                current_hashes.add(node.hash)

        return nodes_to_run

    async def _ahandle_upserts(
        self,
        nodes: Sequence[BaseNode],
        store_doc_text: bool = True,
    ) -> Sequence[BaseNode]:
        """Handle docstore upserts by checking hashes and ids."""
        assert self.docstore is not None
        if self.upsert_by_ref_doc:
            return await self._ahandle_ref_doc_upserts(nodes)

        doc_ids_from_nodes = set()
        deduped_nodes_to_run = []
        for node in nodes:
            ref_doc_id = node.ref_doc_id if node.ref_doc_id else node.id_
            doc_ids_from_nodes.add(ref_doc_id)
            existing_hash = await self.docstore.aget_document_hash(ref_doc_id)
            if not existing_hash:
                # document doesn't exist, so add it
                deduped_nodes_to_run.append(node)
            elif existing_hash and existing_hash != node.hash:
                await self.docstore.adelete_ref_doc(ref_doc_id, raise_error=False)

                if self.vector_store is not None:
                    await self.vector_store.adelete(ref_doc_id)

                deduped_nodes_to_run.append(node)
            else:
                continue  # document exists and is unchanged, so skip it

        if self.docstore_strategy == DocstoreStrategy.UPSERTS_AND_DELETE:
            # Identify missing docs and delete them from docstore and vector store
            existing_doc_ids_before = set(
                (await self.docstore.aget_all_document_hashes()).values()
            )
            doc_ids_to_delete = existing_doc_ids_before - doc_ids_from_nodes
            for ref_doc_id in doc_ids_to_delete:
                await self.docstore.adelete_document(ref_doc_id)

                if self.vector_store is not None:
                    await self.vector_store.adelete(ref_doc_id)

        return deduped_nodes_to_run

    async def _ahandle_ref_doc_upserts(
        self, nodes: Sequence[BaseNode]
    ) -> Sequence[BaseNode]:
        """Upsert nodes as whole source documents, grouped by ``ref_doc_id``."""
        assert self.docstore is not None

        doc_hashes = _get_doc_hashes(nodes)
        to_ingest, to_replace, to_keep = _plan_document_upserts(
            doc_hashes,
            {d: await self.docstore.aget_document_hash(d) for d in doc_hashes},
            {d: await self.docstore.aget_ref_doc_info(d) for d in doc_hashes},
        )

        for ref_doc_id in to_replace:
            await self.docstore.adelete_ref_doc(ref_doc_id, raise_error=False)
            if self.vector_store is not None:
                await self.vector_store.adelete(ref_doc_id)

        if self.docstore_strategy == DocstoreStrategy.UPSERTS_AND_DELETE:
            existing = await self.docstore.aget_all_document_hashes()
            for ref_doc_id in set(existing.values()) - to_keep:
                await self.docstore.adelete_ref_doc(ref_doc_id, raise_error=False)
                await self.docstore.adelete_document(ref_doc_id, raise_error=False)
                if self.vector_store is not None:
                    await self.vector_store.adelete(ref_doc_id)

        return [n for n in nodes if (n.ref_doc_id or n.id_) in to_ingest]

    @dispatcher.span
    async def arun(
        self,
        show_progress: bool = False,
        documents: Optional[List[Document]] = None,
        nodes: Optional[Sequence[BaseNode]] = None,
        cache_collection: Optional[str] = None,
        in_place: bool = True,
        store_doc_text: bool = True,
        num_workers: Optional[int] = None,
        **kwargs: Any,
    ) -> Sequence[BaseNode]:
        """
        Run a series of transformations on a set of nodes.

        If a vector store is provided, nodes with embeddings will be added to the vector store.

        If a vector store + docstore are provided, the docstore will be used to de-duplicate documents.

        Args:
            show_progress (bool, optional): Shows execution progress bar(s). Defaults to False.
            documents (Optional[List[Document]], optional): Set of documents to be transformed. Defaults to None.
            nodes (Optional[Sequence[BaseNode]], optional): Set of nodes to be transformed. Defaults to None.
            cache_collection (Optional[str], optional): Cache for transformations. Defaults to None.
            in_place (bool, optional): Whether transformations creates a new list for transformed nodes or modifies the
                array passed to `run_transformations`. Defaults to True.
            store_doc_text (bool, optional): Whether to store the document texts. Defaults to True.
            num_workers (Optional[int], optional): The number of parallel processes to use.
                If set to None, then sequential compute is used. Defaults to None.

        Returns:
            Sequence[BaseNode]: The set of transformed Nodes/Documents

        """
        input_nodes = self._prepare_inputs(documents, nodes)

        effective_strategy = self.docstore_strategy
        if (
            self.docstore is not None
            and self.vector_store is None
            and self.docstore_strategy
            in (DocstoreStrategy.UPSERTS, DocstoreStrategy.UPSERTS_AND_DELETE)
        ):
            warnings.warn(
                f"docstore_strategy='{self.docstore_strategy.value}' requires a vector store "
                "to apply upsert/delete semantics; falling back to 'duplicates_only' for this run. "
                "pipeline.docstore_strategy is unchanged.",
                UserWarning,
                stacklevel=3,
            )
            effective_strategy = DocstoreStrategy.DUPLICATES_ONLY

        # check if we need to dedup
        if self.docstore is not None and self.vector_store is not None:
            if effective_strategy in (
                DocstoreStrategy.UPSERTS,
                DocstoreStrategy.UPSERTS_AND_DELETE,
            ):
                nodes_to_run = await self._ahandle_upserts(
                    input_nodes, store_doc_text=store_doc_text
                )
            elif effective_strategy == DocstoreStrategy.DUPLICATES_ONLY:
                nodes_to_run = await self._ahandle_duplicates(
                    input_nodes, store_doc_text=store_doc_text
                )
            else:
                raise ValueError(f"Invalid docstore strategy: {effective_strategy}")
        elif self.docstore is not None and self.vector_store is None:
            nodes_to_run = await self._ahandle_duplicates(
                input_nodes, store_doc_text=store_doc_text
            )
        else:
            nodes_to_run = input_nodes

        if num_workers and num_workers > 1:
            num_cpus = multiprocessing.cpu_count()
            if num_workers > num_cpus:
                warnings.warn(
                    "Specified num_workers exceed number of CPUs in the system. "
                    "Setting `num_workers` down to the maximum CPU count.",
                    stacklevel=2,
                )
                num_workers = num_cpus

            loop = asyncio.get_running_loop()
            with ProcessPoolExecutor(max_workers=num_workers) as p:
                node_batches = self._node_batcher(
                    num_batches=num_workers, nodes=nodes_to_run
                )
                tasks = [
                    loop.run_in_executor(
                        p,
                        partial(
                            _arun_transformations_worker,
                            transformations=self.transformations,
                            in_place=in_place,
                            cache=self.cache if not self.disable_cache else None,
                            cache_collection=cache_collection,
                        ),
                        batch,
                    )
                    for batch in node_batches
                ]
                worker_results: Sequence[tuple] = await asyncio.gather(*tasks)
                nodes = []
                for result_nodes, cache_entries in worker_results:
                    nodes.extend(result_nodes)
                    if cache_entries:
                        collection = cache_collection or self.cache.collection
                        for key, val in cache_entries.items():
                            self.cache.cache.put(key, val, collection=collection)
        else:
            nodes = await arun_transformations(  # type: ignore
                nodes_to_run,
                self.transformations,
                show_progress=show_progress,
                cache=self.cache if not self.disable_cache else None,
                cache_collection=cache_collection,
                in_place=in_place,
                **kwargs,
            )
            nodes = nodes

        nodes = nodes or []

        if self.vector_store is not None:
            nodes_with_embeddings = [n for n in nodes if n.embedding is not None]
            if nodes_with_embeddings:
                await self.vector_store.async_add(nodes_with_embeddings)

        if self.docstore is not None:
            await self._aupdate_docstore(
                nodes_to_run,
                effective_strategy=effective_strategy,
                store_doc_text=store_doc_text,
            )

        return nodes

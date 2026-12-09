import json
import logging
import os
import re

from typing import Any, Callable, Dict, List, Optional, cast

from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.callbacks.base import CallbackManager
from llama_index.core.constants import DEFAULT_SIMILARITY_TOP_K
from llama_index.core.indices.vector_store.base import VectorStoreIndex
from llama_index.core.schema import (
    BaseNode,
    IndexNode,
    NodeWithScore,
    QueryBundle,
    MetadataMode,
)
from llama_index.core.storage.docstore.types import BaseDocumentStore
from llama_index.core.vector_stores.types import MetadataFilters
from llama_index.core.vector_stores.utils import (
    node_to_metadata_dict,
    metadata_dict_to_node,
    build_metadata_filter_fn,
)

import bm25s
import Stemmer
import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_PERSIST_ARGS = {
    "similarity_top_k": "similarity_top_k",
    "_verbose": "verbose",
    "corpus_weight_mask": "corpus_weight_mask",
    "token_pattern": "token_pattern",
    "cjk_bigram": "cjk_bigram",
}

DEFAULT_PERSIST_FILENAME = "retriever.json"

# Han, Hiragana, Katakana and Hangul runs. These scripts are written without
# spaces between words, so the default token_pattern turns a whole sentence
# into a single token that a query term can never match.
_CJK_RUN = re.compile(
    "[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"  # Han
    "\u3040-\u309f\u30a0-\u30ff"  # Hiragana, Katakana
    "\uac00-\ud7a3]+"  # Hangul
)


class BM25Retriever(BaseRetriever):
    r"""
    A BM25 retriever that uses the BM25 algorithm to retrieve nodes.

    Args:
        nodes (List[BaseNode], optional):
            The nodes to index. If not provided, an existing BM25 object must be passed.
        stemmer (Stemmer.Stemmer, optional):
            The stemmer to use. Defaults to an english stemmer.
        language (str, optional):
            The language to use for stopword removal. Defaults to "en".
        existing_bm25 (bm25s.BM25, optional):
            An existing BM25 object to use. If not provided, nodes must be passed.
        similarity_top_k (int, optional):
            The number of results to return. Defaults to DEFAULT_SIMILARITY_TOP_K.
        callback_manager (CallbackManager, optional):
            The callback manager to use. Defaults to None.
        objects (List[IndexNode], optional):
            The objects to retrieve. Defaults to None.
        object_map (dict, optional):
            A map of object IDs to nodes. Defaults to None.
        token_pattern (str, optional):
            The token pattern to use. Defaults to (?u)\\b\\w\\w+\\b.
        skip_stemming (bool, optional):
            Whether to skip stemming. Defaults to False.
        cjk_bigram (bool, optional):
            Whether to tokenize runs of CJK characters (Han, Hiragana,
            Katakana, Hangul) into character bigrams. CJK text has no spaces
            between words, so with the default token pattern a whole sentence
            becomes a single token and CJK queries score 0.0 against every
            document. When enabled, CJK runs are split into bigrams while
            non-CJK text keeps going through bm25s tokenization (token
            pattern, stopwords and stemming still apply to it). This is a
            zero-dependency fallback that makes CJK text retrievable, not a
            substitute for a real segmenter such as jieba. Indexes built
            without this option must be rebuilt after enabling it, since
            index-time and query-time tokenization have to agree.
            Defaults to False.
        verbose (bool, optional):
            Whether to show progress. Defaults to False.

    """

    def __init__(
        self,
        nodes: Optional[List[BaseNode]] = None,
        stemmer: Optional[Stemmer.Stemmer] = None,
        language: str = "en",
        existing_bm25: Optional[bm25s.BM25] = None,
        similarity_top_k: int = DEFAULT_SIMILARITY_TOP_K,
        callback_manager: Optional[CallbackManager] = None,
        objects: Optional[List[IndexNode]] = None,
        object_map: Optional[dict] = None,
        verbose: bool = False,
        skip_stemming: bool = False,
        token_pattern: str = r"(?u)\b\w\w+\b",
        cjk_bigram: bool = False,
        filters: Optional[MetadataFilters] = None,
        corpus_weight_mask: Optional[List[int]] = None,
    ) -> None:
        self.stemmer = stemmer or Stemmer.Stemmer("english")
        self.similarity_top_k = similarity_top_k
        self.token_pattern = token_pattern
        self.skip_stemming = skip_stemming
        self.cjk_bigram = cjk_bigram
        self._language = language

        if existing_bm25 is not None:
            self.bm25 = existing_bm25
            self.corpus = existing_bm25.corpus
        else:
            if nodes is None:
                raise ValueError("Please pass nodes or an existing BM25 object.")

            self.corpus = [
                node_to_metadata_dict(node) | {"node_id": node.node_id}
                for node in nodes
            ]

            texts = [
                node.get_content(metadata_mode=MetadataMode.EMBED) for node in nodes
            ]
            if self.cjk_bigram:
                corpus_tokens = [self._tokenize_cjk_bigram(text) for text in texts]
            else:
                corpus_tokens = bm25s.tokenize(
                    texts,
                    stopwords=language,
                    stemmer=self.stemmer if not skip_stemming else None,
                    token_pattern=self.token_pattern,
                    show_progress=verbose,
                )
            self.bm25 = bm25s.BM25()
            self.bm25.index(corpus_tokens, show_progress=verbose)

        if (
            self.bm25.scores.get("num_docs")
            and int(self.bm25.scores["num_docs"]) < self.similarity_top_k
        ):
            if int(self.bm25.scores["num_docs"]) == 0:
                raise ValueError(
                    "No nodes added to the retriever kindly add more data."
                )

            logger.warning(
                "As bm25s.BM25 requires k less than or equal to number of nodes added. Overriding the value of similarity_top_k to number of nodes added."
            )
            self.similarity_top_k = int(self.bm25.scores["num_docs"])

        self.corpus_weight_mask = corpus_weight_mask or None
        if filters and self.corpus:
            # Build a weight mask for each corpus to filter out only relevant nodes
            _corpus_dict = {
                corpus_token["node_id"]: corpus_token for corpus_token in self.corpus
            }
            _query_filter_fn = build_metadata_filter_fn(
                lambda node_id: _corpus_dict[node_id], filters
            )
            self.corpus_weight_mask = [
                int(_query_filter_fn(corpus_token["node_id"]))
                for corpus_token in self.corpus
            ]

            # Check if all nodes were filtered out
            if not any(self.corpus_weight_mask):
                raise ValueError(
                    "All nodes were filtered out by the metadata filters. "
                    "Please adjust your filters or add more data."
                )

        super().__init__(
            callback_manager=callback_manager,
            object_map=object_map,
            objects=objects,
            verbose=verbose,
        )

    def _tokenize_cjk_bigram(
        self, text: str, apply_stopwords: bool = True
    ) -> List[str]:
        """
        Tokenize text with CJK runs split into character bigrams.

        Non-CJK segments go through bm25s tokenization unchanged, so the
        token pattern, stopwords and stemming still apply to them. A CJK run
        of length n yields its n-1 overlapping bigrams; a lone CJK character
        stays a unigram.
        """
        tokens: List[str] = []
        pos = 0
        for match in _CJK_RUN.finditer(text):
            tokens += self._tokenize_non_cjk(text[pos : match.start()], apply_stopwords)
            run = match.group()
            if len(run) == 1:
                tokens.append(run)
            else:
                tokens += [run[i : i + 2] for i in range(len(run) - 1)]
            pos = match.end()
        tokens += self._tokenize_non_cjk(text[pos:], apply_stopwords)
        return tokens

    def _tokenize_non_cjk(self, text: str, apply_stopwords: bool) -> List[str]:
        if not text:
            return []
        return bm25s.tokenize(
            text,
            stopwords=self._language if apply_stopwords else None,
            stemmer=self.stemmer if not self.skip_stemming else None,
            token_pattern=self.token_pattern,
            show_progress=False,
            return_ids=False,
        )[0]

    @classmethod
    def from_defaults(
        cls,
        index: Optional[VectorStoreIndex] = None,
        nodes: Optional[List[BaseNode]] = None,
        docstore: Optional[BaseDocumentStore] = None,
        stemmer: Optional[Stemmer.Stemmer] = None,
        language: str = "en",
        similarity_top_k: int = DEFAULT_SIMILARITY_TOP_K,
        verbose: bool = False,
        skip_stemming: bool = False,
        token_pattern: str = r"(?u)\b\w\w+\b",
        cjk_bigram: bool = False,
        filters: Optional[MetadataFilters] = None,
        # deprecated
        tokenizer: Optional[Callable[[str], List[str]]] = None,
    ) -> "BM25Retriever":
        if tokenizer is not None:
            logger.warning(
                "The tokenizer parameter is deprecated and will be removed in a future release. "
                "Use a stemmer from PyStemmer instead."
            )

        # ensure only one of index, nodes, or docstore is passed
        if sum(bool(val) for val in [index, nodes, docstore]) != 1:
            raise ValueError("Please pass exactly one of index, nodes, or docstore.")

        if index is not None:
            docstore = index.docstore

        if docstore is not None:
            nodes = cast(List[BaseNode], list(docstore.docs.values()))

        assert nodes is not None, (
            "Please pass exactly one of index, nodes, or docstore."
        )

        return cls(
            nodes=nodes,
            stemmer=stemmer,
            language=language,
            similarity_top_k=similarity_top_k,
            verbose=verbose,
            skip_stemming=skip_stemming,
            token_pattern=token_pattern,
            cjk_bigram=cjk_bigram,
            filters=filters,
        )

    def get_persist_args(self) -> Dict[str, Any]:
        """Get Persist Args Dict to Save."""
        return {
            DEFAULT_PERSIST_ARGS[key]: getattr(self, key)
            for key in DEFAULT_PERSIST_ARGS
            if hasattr(self, key)
        }

    def persist(self, path: str, encoding: str = "utf-8", **kwargs: Any) -> None:
        """Persist the retriever to a directory."""
        self.bm25.save(path, corpus=self.corpus, **kwargs)
        with open(
            os.path.join(path, DEFAULT_PERSIST_FILENAME), "w", encoding=encoding
        ) as f:
            json.dump(self.get_persist_args(), f, indent=2)

    @classmethod
    def from_persist_dir(
        cls, path: str, encoding: str = "utf-8", **kwargs: Any
    ) -> "BM25Retriever":
        """Load the retriever from a directory."""
        bm25 = bm25s.BM25.load(path, load_corpus=True, **kwargs)
        with open(os.path.join(path, DEFAULT_PERSIST_FILENAME), encoding=encoding) as f:
            retriever_data = json.load(f)
        return cls(existing_bm25=bm25, **retriever_data)

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        query = query_bundle.query_str
        if self.cjk_bigram:
            tokenized_query = [self._tokenize_cjk_bigram(query, apply_stopwords=False)]
        else:
            tokenized_query = bm25s.tokenize(
                query,
                stemmer=self.stemmer if not self.skip_stemming else None,
                token_pattern=self.token_pattern,
                show_progress=self._verbose,
            )
        indexes, scores = self.bm25.retrieve(
            tokenized_query,
            k=self.similarity_top_k,
            show_progress=self._verbose,
            weight_mask=np.array(self.corpus_weight_mask)
            if self.corpus_weight_mask
            else None,
        )

        # batched, but only one query
        indexes = indexes[0]
        scores = scores[0]

        nodes: List[NodeWithScore] = []
        for idx, score in zip(indexes, scores):
            # idx can be an int or a dict of the node
            if isinstance(idx, dict):
                node = metadata_dict_to_node(idx)
            else:
                node_dict = self.corpus[int(idx)]
                node = metadata_dict_to_node(node_dict)
            nodes.append(NodeWithScore(node=node, score=float(score)))

        return nodes

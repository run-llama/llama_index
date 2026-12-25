---
title: Node Postprocessor Modules
---

Node postprocessors run between retrieval and response synthesis: they take the nodes returned by a retriever and transform, filter, or re-order them before the LLM sees them. The most common kind is a **reranker**, covered immediately below.

:::caution[Metadata filters do not constrain node expansion]
`MetadataFilters` are applied by the vector store query only. They are
**not** re-checked when a component later fetches or expands nodes:

- `AutoMergingRetriever` can merge filtered children back into a parent
  node that contains sections the filter excluded.
- `PrevNextNodePostprocessor` fetches neighbouring nodes from the
  docstore without applying the retriever's filter.
- `RecursiveRetriever` returns nodes referenced through `node_dict`
  without applying the root retriever's filter.
- `MetadataReplacementPostProcessor` (sentence-window retrieval)
  substitutes window text captured at ingestion time, which can contain
  neighbouring sentences the filter excluded.

A metadata filter on its own is therefore **not a tenant/ACL boundary**
when combined with these components. If you rely on per-node filters
for access control, scope the index and docstore per tenant, or apply
your filter again after post-processing. See
[#24630](https://github.com/run-llama/llama_index/issues/24630) for the
full analysis and repro.
:::

## Choosing a reranker

- No API key, local, recommended default: [`SentenceTransformerRerank`](#sentencetransformerrerank), a cross-encoder via `sentence-transformers`. Use `cross-encoder/ms-marco-MiniLM-L6-v2` for speed, `Qwen/Qwen3-Reranker-0.6B` for stronger multilingual quality.
- Hosted API, minimal setup: [`CohereRerank`](#coherererank), [`JinaRerank`](#jinarerank), [`VoyageAIRerank`](/python/examples/node_postprocessor/voyageairerank), [`MixedbreadAIRerank`](/python/examples/node_postprocessor/mixedbreadairerank), [`NVIDIARerank`](/python/examples/node_postprocessor/nvidiarerank).
- Highest quality, latency tolerant: [`LLMRerank`](#llm-rerank), [`RankGPTRerank`](#beta-rankgpt), [`RankLLMRerank`](#rankllm). These use an LLM itself to judge relevance.
- Token-level late interaction: [`ColbertRerank`](#colbert-reranker), useful for narrow technical terminology.
- Multimodal (documents as images): [`ColPaliRerank`](/python/examples/node_postprocessor/colpalirerank).

See also the [rerankers overview page](/python/framework/module_guides/models/rerankers) for a broader framing.

## SimilarityPostprocessor

Used to remove nodes that are below a similarity score threshold.

```python
from llama_index.core.postprocessor import SimilarityPostprocessor

postprocessor = SimilarityPostprocessor(similarity_cutoff=0.7)

postprocessor.postprocess_nodes(nodes)
```

## KeywordNodePostprocessor

Used to ensure certain keywords are either excluded or included.

```python
from llama_index.core.postprocessor import KeywordNodePostprocessor

postprocessor = KeywordNodePostprocessor(
    required_keywords=["word1", "word2"], exclude_keywords=["word3", "word4"]
)

postprocessor.postprocess_nodes(nodes)
```

## MetadataReplacementPostProcessor

Used to replace the node content with a field from the node metadata. If the field is not present in the metadata, then the node text remains unchanged. Most useful when used in combination with the `SentenceWindowNodeParser`.

```python
from llama_index.core.postprocessor import MetadataReplacementPostProcessor

postprocessor = MetadataReplacementPostProcessor(
    target_metadata_key="window",
)

postprocessor.postprocess_nodes(nodes)
```

## LongContextReorder

Models struggle to access significant details found in the center of extended contexts. [A study](https://arxiv.org/abs/2307.03172) observed that the best performance typically arises when crucial data is positioned at the start or conclusion of the input context. Additionally, as the input context lengthens, performance drops notably, even in models designed for long contexts.

This module will re-order the retrieved nodes, which can be helpful in cases where a large top-k is needed.

```python
from llama_index.core.postprocessor import LongContextReorder

postprocessor = LongContextReorder()

postprocessor.postprocess_nodes(nodes)
```

## SentenceEmbeddingOptimizer

This postprocessor optimizes token usage by removing sentences that are not relevant to the query (this is done using embeddings).

The percentile cutoff is a measure for using the top percentage of relevant sentences.

The threshold cutoff can be specified instead, which uses a raw similarity cutoff for picking which sentences to keep.

```python
from llama_index.core.postprocessor import SentenceEmbeddingOptimizer

postprocessor = SentenceEmbeddingOptimizer(
    embed_model=service_context.embed_model,
    percentile_cutoff=0.5,
    # threshold_cutoff=0.7
)

postprocessor.postprocess_nodes(nodes)
```

A full notebook guide can be found [here](/python/examples/node_postprocessor/optimizerdemo)

## CohereRerank

Uses the "Cohere ReRank" functionality to re-order nodes, and returns the top N nodes.

```python
from llama_index.postprocessor.cohere_rerank import CohereRerank

postprocessor = CohereRerank(
    top_n=2, model="rerank-v3.5", api_key="YOUR COHERE API KEY"
)

postprocessor.postprocess_nodes(nodes)
```

Full notebook guide is available [here](/python/examples/node_postprocessor/coherererank).

## SentenceTransformerRerank

Uses the cross-encoders from the `sentence-transformer` package to re-order nodes, and returns the top N nodes.

```python
from llama_index.core.postprocessor import SentenceTransformerRerank

# We choose a model with relatively high speed and decent accuracy.
postprocessor = SentenceTransformerRerank(
    model="cross-encoder/ms-marco-MiniLM-L2-v2", top_n=3
)

postprocessor.postprocess_nodes(nodes)
```

Full notebook guide is available [here](/python/examples/node_postprocessor/sentencetransformerrerank).

Please also refer to the [`sentence-transformers` docs](https://sbert.net/docs/cross_encoder/pretrained_models.html) for a more complete list of cross-encoder models with speed/accuracy tradeoffs. The constructor's `model` argument defaults to `cross-encoder/stsb-distilroberta-base`, which was trained for semantic textual similarity rather than passage re-ranking. For retrieval workloads we strongly recommend passing an MS MARCO-trained model like `cross-encoder/ms-marco-MiniLM-L6-v2` (shown above is the smaller `L2` variant) or a modern option like `Qwen/Qwen3-Reranker-0.6B` (see below).

For stronger accuracy on multilingual content, swap in a recent cross-encoder such as [`Qwen/Qwen3-Reranker-0.6B`](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B):

```python
from llama_index.core.postprocessor import SentenceTransformerRerank

postprocessor = SentenceTransformerRerank(
    model="Qwen/Qwen3-Reranker-0.6B", top_n=3
)

postprocessor.postprocess_nodes(nodes)
```

This still runs locally with no API key, at the cost of extra compute per query compared to the MiniLM baselines.

## LLM Rerank

Uses a LLM to re-order nodes by asking the LLM to return the relevant documents and a score of how relevant they are. Returns the top N ranked nodes.

```python
from llama_index.core.postprocessor import LLMRerank

postprocessor = LLMRerank(top_n=2, service_context=service_context)

postprocessor.postprocess_nodes(nodes)
```

Full notebook guide is available [her for Gatsby](/python/examples/node_postprocessor/llmreranker-gatsby) and [here for Lyft 10K documents](/python/examples/node_postprocessor/llmreranker-lyft-10k).

## JinaRerank

Uses the "Jina ReRank" functionality to re-order nodes, and returns the top N nodes.

```python
from llama_index.postprocessor.jinaai_rerank import JinaRerank

postprocessor = JinaRerank(
    top_n=2,
    model="jina-reranker-v2-base-multilingual",
    api_key="YOUR JINA API KEY",
)

postprocessor.postprocess_nodes(nodes)
```

Full notebook guide is available [here](/python/examples/node_postprocessor/jinarerank).

## FixedRecencyPostprocessor

This postprocessor returns the top K nodes sorted by date. This assumes there is a `date` field to parse in the metadata of each node.

```python
from llama_index.core.postprocessor import FixedRecencyPostprocessor

postprocessor = FixedRecencyPostprocessor(
    tok_k=1, date_key="date"  # the key in the metadata to find the date
)

postprocessor.postprocess_nodes(nodes)
```

![](./../../../_static/node_postprocessors/recency.png)

A full notebook guide is available [here](/python/examples/node_postprocessor/recencypostprocessordemo).

## EmbeddingRecencyPostprocessor

This postprocessor returns the top K nodes after sorting by date and removing older nodes that are too similar after measuring embedding similarity.

```python
from llama_index.core.postprocessor import EmbeddingRecencyPostprocessor

postprocessor = EmbeddingRecencyPostprocessor(
    service_context=service_context, date_key="date", similarity_cutoff=0.7
)

postprocessor.postprocess_nodes(nodes)
```

A full notebook guide is available [here](/python/examples/node_postprocessor/recencypostprocessordemo).

## TimeWeightedPostprocessor

This postprocessor returns the top K nodes applying a time-weighted rerank to each node. Each time a node is retrieved, the time it was retrieved is recorded. This biases search to favor information that has not been returned in a query yet.

```python
from llama_index.core.postprocessor import TimeWeightedPostprocessor

postprocessor = TimeWeightedPostprocessor(time_decay=0.99, top_k=1)

postprocessor.postprocess_nodes(nodes)
```

A full notebook guide is available [here](/python/examples/node_postprocessor/timeweightedpostprocessordemo).

## (Beta) PIINodePostprocessor

The PII (Personal Identifiable Information) postprocessor removes information that might be a security risk. It does this by using NER (either with a dedicated NER model, or with a local LLM model).

### LLM Version

```python
from llama_index.core.postprocessor import PIINodePostprocessor

postprocessor = PIINodePostprocessor(
    service_context=service_context  # this should be setup with an LLM you trust
)

postprocessor.postprocess_nodes(nodes)
```

### NER Version

This version uses the default local model from Hugging Face that is loaded when you run `pipeline("ner")`.

```python
from llama_index.core.postprocessor import NERPIINodePostprocessor

postprocessor = NERPIINodePostprocessor()

postprocessor.postprocess_nodes(nodes)
```

A full notebook guide for both can be found [here](/python/examples/node_postprocessor/pii).

## (Beta) PrevNextNodePostprocessor

Uses pre-defined settings to read the `Node` relationships and fetch either all nodes that come previously, next, or both.

This is useful when you know the relationships point to important data (either before, after, or both) that should be sent to the LLM if that node is retrieved.

```python
from llama_index.core.postprocessor import PrevNextNodePostprocessor

postprocessor = PrevNextNodePostprocessor(
    docstore=index.docstore,
    num_nodes=1,  # number of nodes to fetch when looking forwards or backwards
    mode="next",  # can be either 'next', 'previous', or 'both'
)

postprocessor.postprocess_nodes(nodes)
```

![](./../../../_static/node_postprocessors/prev_next.png)

## (Beta) AutoPrevNextNodePostprocessor

The same as PrevNextNodePostprocessor, but lets the LLM decide the mode (next, previous, or both).

```python
from llama_index.core.postprocessor import AutoPrevNextNodePostprocessor

postprocessor = AutoPrevNextNodePostprocessor(
    docstore=index.docstore,
    service_context=service_context,
    num_nodes=1,  # number of nodes to fetch when looking forwards or backwards)
)
postprocessor.postprocess_nodes(nodes)
```

A full example notebook is available [here](/python/examples/node_postprocessor/prevnextpostprocessordemo).

## (Beta) RankGPT

Uses RankGPT agent to rerank documents according to relevance. Returns the top N ranked nodes.

```python
from llama_index.postprocessor.rankgpt_rerank import RankGPTRerank

postprocessor = RankGPTRerank(top_n=3, llm=OpenAI(model="gpt-4o-mini"))

postprocessor.postprocess_nodes(nodes)
```

Full notebook guide is available [here](/python/examples/node_postprocessor/rankgpt).

## Colbert Reranker

Uses Colbert V2 model as a reranker to rerank documents according to the fine-grained similarity between query tokens and passage tokens. Returns the top N ranked nodes.

```python
from llama_index.postprocessor.colbert_rerank import ColbertRerank

colbert_reranker = ColbertRerank(
    top_n=5,
    model="colbert-ir/colbertv2.0",
    tokenizer="colbert-ir/colbertv2.0",
    keep_retrieval_score=True,
)

query_engine = index.as_query_engine(
    similarity_top_k=10,
    node_postprocessors=[colbert_reranker],
)
response = query_engine.query(
    query_str,
)
```

Full notebook guide is available [here](/python/examples/node_postprocessor/colbertrerank).

## rankLLM

Uses models from [rankLLM](https://github.com/castorini/rank_llm) to rerank documents. Returns the top N ranked nodes.

```python
from llama_index.postprocessor.rankllm_rerank import RankLLMRerank

# RankZephyr reranker, return top 5 candidates
reranker = RankLLMRerank(model="rank_zephyr", top_n=5)
reranker.postprocess_nodes(nodes)
```

A full [notebook example is available](/python/examples/node_postprocessor/rankllm).

## All notebooks

Local / self-hosted rerankers:

- [SentenceTransformer Rerank](/python/examples/node_postprocessor/sentencetransformerrerank): cross-encoders via `sentence-transformers` (recommended default for local reranking).
- [FlagEmbedding Reranker](/python/examples/node_postprocessor/flagembeddingreranker): `BAAI/bge-reranker-*` family.
- [Colbert Rerank](/python/examples/node_postprocessor/colbertrerank): token-level late interaction with ColBERT v2.
- [OpenVINO Rerank](/python/examples/node_postprocessor/openvino_rerank): Intel-optimized cross-encoder inference.
- [RankLLM](/python/examples/node_postprocessor/rankllm): instruction-tuned listwise LLM rerankers (RankZephyr, RankVicuna).

Hosted API rerankers:

- [Cohere Rerank](/python/examples/node_postprocessor/coherererank)
- [JinaAI Rerank](/python/examples/node_postprocessor/jinarerank)
- [Mixedbread AI Rerank](/python/examples/node_postprocessor/mixedbreadairerank)
- [VoyageAI Rerank](/python/examples/node_postprocessor/voyageairerank)
- [NVIDIA Rerank (NIM)](/python/examples/node_postprocessor/nvidiarerank)
- [IBM watsonx.ai](/python/examples/node_postprocessor/ibm_watsonx)

LLM-as-reranker:

- [LLM Reranker Gatsby](/python/examples/node_postprocessor/llmreranker-gatsby)
- [LLM Reranker Lyft 10k](/python/examples/node_postprocessor/llmreranker-lyft-10k)
- [Structured LLM Reranker Lyft 10k](/python/examples/node_postprocessor/structured-llmreranker-lyft-10k)
- [RankGPT](/python/examples/node_postprocessor/rankgpt)

Multimodal rerankers:

- [ColPali Rerank](/python/examples/node_postprocessor/colpalirerank): vision-language reranking over document images.

Other node postprocessors:

- [Sentence Optimizer](/python/examples/node_postprocessor/optimizerdemo)
- [Recency](/python/examples/node_postprocessor/recencypostprocessordemo)
- [Time Weighted](/python/examples/node_postprocessor/timeweightedpostprocessordemo)
- [PII](/python/examples/node_postprocessor/pii)
- [PrevNext](/python/examples/node_postprocessor/prevnextpostprocessordemo)
- [Metadata Replacement](/python/examples/node_postprocessor/metadatareplacementdemo)
- [Long Context Reorder](/python/examples/node_postprocessor/longcontextreorder)

---
title: Response Modes
---

Right now, we support the following options:

- `refine`: **_create and refine_** an answer by sequentially going through each retrieved text chunk.
  This makes a separate LLM call per Node/retrieved chunk.

  **Details:** the first chunk is used in a query using the
  `text_qa_template` prompt. Then the answer and the next chunk (as well as the original question) are used
  in another query with the `refine_template` prompt. And so on until all chunks have been parsed.

  If a chunk is too large to fit within the window (considering the prompt size), it is split using a `TokenTextSplitter`
  (allowing some text overlap between chunks) and the (new) additional chunks are considered as chunks
  of the original chunks collection (and thus queried with the `refine_template` as well).

  Good for more detailed answers.

- `compact` (default): similar to `refine` but **_compact_** (concatenate) the chunks beforehand, resulting in less LLM calls.

  **Details:** stuff as many text (concatenated/packed from the retrieved chunks) that can fit within the context window
  (considering the maximum prompt size between `text_qa_template` and `refine_template`).
  If the text is too long to fit in one prompt, it is split in as many parts as needed
  (using a `TokenTextSplitter` and thus allowing some overlap between text chunks).

  Each text part is considered a "chunk" and is sent to the `refine` synthesizer.

  In short, it is like `refine`, but with less LLM calls.

- `tree_summarize`: Query the LLM using the `summary_template` prompt as many times as needed so that all concatenated chunks
  have been queried, resulting in as many answers that are themselves recursively used as chunks in a `tree_summarize` LLM call
  and so on, until there's only one chunk left, and thus only one final answer.

  **Details:** concatenate the chunks as much as possible to fit within the context window using the `summary_template` prompt,
  and split them if needed (again with a `TokenTextSplitter` and some text overlap). Then, query each resulting chunk/split against
  `summary_template` (there is no **_refine_** query !) and get as many answers.

  If there is only one answer (because there was only one chunk), then it's the final answer.

  If there are more than one answer, these themselves are considered as chunks and sent recursively
  to the `tree_summarize` process (concatenated/splitted-to-fit/queried).

  To summarize a collection that exceeds the LLM's context window, use a
  `SummaryIndex` with its default retriever. It returns all nodes, while a
  top-k retriever only passes the selected nodes to the summarizer.

  Given a list of `Document` objects and a configured LLM:

  ```python
  from llama_index.core import SummaryIndex

  index = SummaryIndex.from_documents(documents)
  query_engine = index.as_query_engine(response_mode="tree_summarize")
  response = query_engine.query(
      "Summarize the main findings across all documents."
  )
  print(response)
  ```

  Recursive summaries can omit details, so check important claims against the
  source documents.

- `simple_summarize`: Truncates all text chunks to fit into a single LLM prompt. Good for quick
  summarization purposes, but may lose detail due to truncation.
- `no_text`: Only runs the retriever to fetch the nodes that would have been sent to the LLM,
  without actually sending them. Then can be inspected by checking `response.source_nodes`.
- `accumulate`: Given a set of text chunks and the query, apply the query to each text
  chunk while accumulating the responses into an array. Returns a concatenated string of all
  responses. Good for when you need to run the same query separately against each text
  chunk.
- `compact_accumulate`: The same as accumulate, but will "compact" each LLM prompt similar to
  `compact`, and run the same query against each text chunk.

See [Response Synthesizer](/python/framework/module_guides/querying/response_synthesizers) to learn more.

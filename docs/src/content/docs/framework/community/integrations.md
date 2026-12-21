---
title: Integrations
---

LlamaIndex has a number of community integrations, from vector stores, to prompt trackers, tracers, and more!

## Data Loaders

Data loaders (readers) live in the [`readers` directory](https://github.com/run-llama/llama_index/tree/main/llama-index-integrations/readers) of the LlamaIndex repo, one package per source. See the [data connectors guide](/python/framework/module_guides/loading/connector) for how to use them.

- [WebRouter](https://github.com/yogev-nimble/llama-index-tools-webrouter/tree/main/llama-index-readers-webrouter) (`llama-index-readers-webrouter`): load web pages as Documents with no API key, routed across several extraction providers with fallback

## Agent Tools

Agent tools and tool specs live in the [`tools` directory](https://github.com/run-llama/llama_index/tree/main/llama-index-integrations/tools) of the LlamaIndex repo. See the [tools guide](/python/framework/module_guides/deploying/agents/tools) for how to use them.

- [MCP Toolbox](/python/examples/tools/mcp_toolbox)
- [WebRouter](https://github.com/yogev-nimble/llama-index-tools-webrouter) (`llama-index-tools-webrouter`): web search and page extraction with no API key, routed across several providers with fallback

## LlamaPacks -- Code Templates

LlamaPacks are deprecated. See the [dedicated page](/python/framework/community/llama_packs) for details.

## LLMs

We support [a huge number of LLMs](/python/framework/module_guides/models/llms/modules).

## Observability/Tracing/Evaluation

Check out our [one-click observability](/python/framework/module_guides/observability) page
for full tracing integrations.

## Experiment Tracking

- [Kiln](https://github.com/Kiln-AI/Kiln/tree/main/libs/core#taking-kiln-rag-to-production)
- [MLflow](/python/examples/observability/mlflow)

## Structured Outputs

- [Guidance](/python/framework/community/integrations/guidance)
- [LLM Format Enforcer](/python/framework/community/integrations/lmformatenforcer)
- [Guardrails](/python/examples/output_parsing/guardrailsdemo)
- [OpenAI Function Calling](/python/examples/output_parsing/openai_pydantic_program)

## Storage and Managed Indexes

- [Vector Stores](/python/framework/community/integrations/vector_stores)
- [Managed Indices](/python/framework/community/integrations/managed_indices)

## Application Frameworks

- [Streamlit](https://blog.streamlit.io/build-a-chatbot-with-custom-data-sources-powered-by-llamaindex/)
- [Chainlit](https://docs.chainlit.io/integrations/llama-index)
- [CopilotKit](https://docs.copilotkit.ai/llamaindex/quickstart)

## Distributed Compute

- [LlamaIndex + Ray](https://www.anyscale.com/blog/build-and-scale-a-powerful-query-engine-with-llamaindex-ray)

## Other

- [ChatGPT Plugins](/python/framework/community/integrations/chatgpt_plugins)
- [Poe](https://github.com/poe-platform/poe-protocol/tree/main/llama_poe)
- [Airbyte](https://airbyte.com/tutorials/airbyte-and-llamaindex-elt-and-chat-with-your-data-warehouse-without-writing-sql)
- [Fleet](/python/framework/community/integrations/fleet_libraries_context)

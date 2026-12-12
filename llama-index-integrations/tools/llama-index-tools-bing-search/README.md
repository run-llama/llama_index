# Bing Search Tool

Microsoft retired the Bing Search APIs on August 11, 2025. The `bing_news_search`, `bing_image_search`, and `bing_video_search` methods in `BingSearchToolSpec` used those endpoints. [Microsoft retirement notice](https://learn.microsoft.com/en-us/lifecycle/announcements/bing-search-api-retirement)

## Use Grounding with Bing Search

Microsoft Foundry can answer a question using current public web sources and return URL citations. Its output is a grounded answer. Applications that consumed raw news, image, or video records need to adapt their result handling.

Create a Grounding with Bing Search connection in your Foundry project and choose a model deployment that supports the tool. Set `FOUNDRY_PROJECT_ENDPOINT`, `FOUNDRY_MODEL_DEPLOYMENT_NAME`, and `BING_PROJECT_CONNECTION_ID` to your project URL, deployment name, and full connection resource ID. Sign in with an identity that can use the project. [Microsoft setup guide and supported models](https://learn.microsoft.com/en-us/azure/foundry/agents/how-to/tools/bing-tools)

Install the LlamaIndex and Foundry clients:

```shell
pip install llama-index-core "azure-ai-projects>=2,<3" azure-identity
```

Wrap the Foundry request in a LlamaIndex `FunctionTool`. Its `ToolOutput.raw_output` retains the SDK response, including the answer, citation annotations, and tool-call details.

```python
import os

from azure.ai.projects import AIProjectClient
from azure.identity import DefaultAzureCredential
from llama_index.core.tools import FunctionTool
from openai.types.responses import Response

with (
    DefaultAzureCredential() as credential,
    AIProjectClient(
        endpoint=os.environ["FOUNDRY_PROJECT_ENDPOINT"], credential=credential
    ) as project,
    project.get_openai_client() as client,
):
    def search_web(question: str) -> Response:
        """Answer a question using Bing web sources."""
        return client.responses.create(
            model=os.environ["FOUNDRY_MODEL_DEPLOYMENT_NAME"],
            input=question,
            tool_choice="required",
            tools=[{
                "type": "bing_grounding",
                "bing_grounding": {
                    "search_configurations": [{
                        "project_connection_id": os.environ["BING_PROJECT_CONNECTION_ID"]
                    }]
                },
            }],
        )

    tool = FunctionTool.from_defaults(fn=search_web)
    response = tool.call(question="What is the latest Python release?").raw_output
```

Read the answer from `response.output_text` and the structured items from `response.output`. When displaying results to users, retain the website citations and the Bing search query links. Microsoft describes how to render both in its [display requirements](https://learn.microsoft.com/en-us/azure/foundry/agents/how-to/tools/bing-tools#how-to-display-search-results).

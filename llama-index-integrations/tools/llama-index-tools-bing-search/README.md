# Bing Search Tool

Microsoft retired the Bing Search APIs on August 11, 2025. The `bing_news_search`, `bing_image_search`, and `bing_video_search` methods in `BingSearchToolSpec` used those endpoints. [Microsoft retirement notice](https://learn.microsoft.com/en-us/lifecycle/announcements/bing-search-api-retirement)

## Use Grounding with Bing Search

Microsoft Foundry can answer a question using current public web sources and return URL citations. Its output is a grounded answer. Applications that consumed raw news, image, or video records need to adapt their result handling.

Create a Grounding with Bing Search connection in your Foundry project and choose a model deployment that supports the tool. Set `FOUNDRY_PROJECT_ENDPOINT`, `FOUNDRY_MODEL_DEPLOYMENT_NAME`, and `BING_PROJECT_CONNECTION_ID` to your project URL, deployment name, and full connection resource ID. Sign in with an identity that can use the project. [Microsoft setup guide and supported models](https://learn.microsoft.com/en-us/azure/foundry/agents/how-to/tools/bing-tools)

Install the LlamaIndex and Foundry clients:

```shell
pip install llama-index-core "azure-ai-projects>=2,<3" azure-identity
```

The following LlamaIndex tool returns the answer and source links directly to the caller. You can also pass it in an agent's `tools` list while the project client is open.

```python
import os

from azure.ai.projects import AIProjectClient
from azure.identity import DefaultAzureCredential
from llama_index.core.tools import FunctionTool

with (
    DefaultAzureCredential() as credential,
    AIProjectClient(
        endpoint=os.environ["FOUNDRY_PROJECT_ENDPOINT"], credential=credential
    ) as project,
    project.get_openai_client() as client,
):
    def search_web(question: str) -> str:
        """Answer a question using Bing web sources and return the citations."""
        response = client.responses.create(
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
        links = [
            citation.url
            for item in response.output if item.type == "message"
            for part in item.content if part.type == "output_text"
            for citation in part.annotations if citation.type == "url_citation"
        ]
        return "\n".join([response.output_text, *links])

    tool = FunctionTool.from_defaults(fn=search_web, return_direct=True)
    print(tool.call(question="What is the latest Python release?").content)
```

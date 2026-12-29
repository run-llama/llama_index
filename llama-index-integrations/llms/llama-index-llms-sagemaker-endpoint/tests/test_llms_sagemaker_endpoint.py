import json
from io import BytesIO
from unittest.mock import Mock

import pytest

from llama_index.core.base.llms.base import BaseLLM
from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.llms.sagemaker_endpoint import SageMakerLLM


@pytest.fixture
def runtime_client(monkeypatch: pytest.MonkeyPatch) -> Mock:
    def invoke_endpoint(*, Body: bytes, **kwargs: object) -> dict:
        prompt = json.loads(Body)["inputs"]
        response = json.dumps([{"generated_text": f"{prompt} Paris."}])
        return {"Body": BytesIO(response.encode("utf-8"))}

    client = Mock()
    client.invoke_endpoint.side_effect = invoke_endpoint
    monkeypatch.setattr(
        "llama_index.llms.sagemaker_endpoint.base.get_aws_service_client",
        Mock(return_value=client),
    )
    return client


def test_llm_class() -> None:
    names_of_base_classes = [b.__name__ for b in SageMakerLLM.__mro__]
    assert BaseLLM.__name__ in names_of_base_classes


def test_complete_formats_sagemaker_request(runtime_client: Mock) -> None:
    llm = SageMakerLLM(endpoint_name="test-endpoint", system_prompt="Be concise.")

    response = llm.complete("What is the capital of France?", max_new_tokens=10)

    assert response.text == " Paris."
    runtime_client.invoke_endpoint.assert_called_once()
    request = runtime_client.invoke_endpoint.call_args.kwargs
    assert request["EndpointName"] == "test-endpoint"
    assert request["ContentType"] == request["Accept"] == "application/json"
    assert json.loads(request["Body"]) == {
        "inputs": (
            "<s> [INST] <<SYS>>\n Be concise. \n<</SYS>>\n\n "
            "What is the capital of France? [/INST]"
        ),
        "parameters": {"temperature": 0.5, "max_new_tokens": 10},
    }


def test_chat_formats_sagemaker_request(runtime_client: Mock) -> None:
    llm = SageMakerLLM(endpoint_name="test-endpoint")

    response = llm.chat(
        [
            ChatMessage(role=MessageRole.SYSTEM, content="Be concise."),
            ChatMessage(role=MessageRole.USER, content="Name a country in Europe."),
            ChatMessage(role=MessageRole.ASSISTANT, content="France."),
            ChatMessage(role=MessageRole.USER, content="What is its capital?"),
        ]
    )

    assert response.message.role == MessageRole.ASSISTANT
    assert response.message.content == " Paris."
    runtime_client.invoke_endpoint.assert_called_once()
    request = runtime_client.invoke_endpoint.call_args.kwargs
    assert json.loads(request["Body"])["inputs"] == (
        "<s> [INST] <<SYS>>\n Be concise. \n<</SYS>>\n\n "
        "Name a country in Europe. [/INST] France. </s>"
        "<s> [INST] What is its capital? [/INST]"
    )

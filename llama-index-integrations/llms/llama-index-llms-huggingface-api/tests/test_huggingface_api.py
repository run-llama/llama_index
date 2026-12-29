import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.llms.huggingface_api import HuggingFaceInferenceAPI
from huggingface_hub.inference._generated.types import ChatCompletionOutput

STUB_MODEL_NAME = "Qwen/Qwen2.5-Coder-32B-Instruct"


@pytest.fixture(name="hf_inference_api")
def fixture_hf_inference_api() -> HuggingFaceInferenceAPI:
    with patch.dict("sys.modules", huggingface_hub=MagicMock()):
        return HuggingFaceInferenceAPI(model_name=STUB_MODEL_NAME)


class TestHuggingFaceInferenceAPI:
    def test_class_name(self, hf_inference_api: HuggingFaceInferenceAPI) -> None:
        assert HuggingFaceInferenceAPI.class_name() == HuggingFaceInferenceAPI.__name__
        assert hf_inference_api.class_name() == HuggingFaceInferenceAPI.__name__

    def test_instantiation(self) -> None:
        mock_hub = MagicMock()
        with patch.dict("sys.modules", huggingface_hub=mock_hub):
            llm = HuggingFaceInferenceAPI(model_name=STUB_MODEL_NAME)

        assert llm.model_name == STUB_MODEL_NAME

        # Check can be both a large language model and an embedding model
        assert isinstance(llm, HuggingFaceInferenceAPI)

        # Confirm Clients are instantiated correctly
        # mock_hub.InferenceClient.assert_called_once_with(
        #     model=STUB_MODEL_NAME, token=None, timeout=None, headers=None, cookies=None
        # )
        # mock_hub.AsyncInferenceClient.assert_called_once_with(
        #     model=STUB_MODEL_NAME, token=None, timeout=None, headers=None, cookies=None
        # )

    def test_chat(self, hf_inference_api: HuggingFaceInferenceAPI) -> None:
        messages = [
            ChatMessage(content="Which movie is the best?"),
            ChatMessage(content="It's Die Hard for sure.", role=MessageRole.ASSISTANT),
            ChatMessage(content="Can you explain why?"),
        ]
        generated_response = (
            " It's based on the book of the same name by James Fenimore Cooper."
        )
        conversational_return = ChatCompletionOutput.parse_obj(
            {
                "choices": [
                    {
                        "message": {
                            "content": generated_response,
                        }
                    }
                ],
            }
        )

        with patch.object(
            hf_inference_api._sync_client,
            "chat_completion",
            return_value=conversational_return,
        ) as mock_conversational:
            response = hf_inference_api.chat(messages=messages)

        assert response.message.role == MessageRole.ASSISTANT
        assert response.message.content == generated_response
        mock_conversational.assert_called_once_with(
            messages=[{"role": m.role.value, "content": m.content} for m in messages],
            model=STUB_MODEL_NAME,
            temperature=0.1,
            max_tokens=256,
        )

    def test_chat_text_generation(
        self, hf_inference_api: HuggingFaceInferenceAPI
    ) -> None:
        mock_message_to_prompt = MagicMock(
            return_value="System: You are an expert movie reviewer\nUser: Which movie is the best?\nAssistant:"
        )
        hf_inference_api.task = "text-generation"
        hf_inference_api.messages_to_prompt = mock_message_to_prompt
        messages = [
            ChatMessage(
                role=MessageRole.SYSTEM, content="You are an expert movie reviewer"
            ),
            ChatMessage(role=MessageRole.USER, content="Which movie is the best?"),
        ]
        conversational_return = "It's Die Hard for sure."

        with patch.object(
            hf_inference_api._sync_client,
            "text_generation",
            return_value=conversational_return,
        ) as mock_complete:
            response = hf_inference_api.chat(messages=messages)

        hf_inference_api.messages_to_prompt.assert_called_once_with(messages)
        assert response.message.role == MessageRole.ASSISTANT
        assert response.message.content == conversational_return
        mock_complete.assert_called_once_with(
            "System: You are an expert movie reviewer\nUser: Which movie is the best?\nAssistant:",
            model=STUB_MODEL_NAME,
            temperature=0.1,
            max_new_tokens=256,
        )

    def test_complete(self, hf_inference_api: HuggingFaceInferenceAPI) -> None:
        prompt = "My favorite color is what?"
        generated_text = '"green" and I love to paint. I have been painting for 30 years and have been'
        generated_response = ChatCompletionOutput.parse_obj(
            {
                "choices": [
                    {
                        "message": {
                            "content": generated_text,
                        }
                    }
                ],
            }
        )
        with patch.object(
            hf_inference_api._sync_client,
            "chat_completion",
            return_value=generated_response,
        ) as mock_chat_completion:
            response = hf_inference_api.complete(prompt)
        mock_chat_completion.assert_called_once_with(
            model=STUB_MODEL_NAME,
            temperature=0.1,
            max_tokens=256,
            messages=[{"role": "user", "content": prompt}],
        )
        assert response.text == generated_text

    @pytest.mark.asyncio
    async def test_achat_after_stream_with_cached_http_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Hub 1.x introduced the cached HTTPX client that exposed #23550.
        pytest.importorskip("huggingface_hub", minversion="1.0")
        import httpx
        from huggingface_hub.inference._generated import _async_client

        def respond(request: httpx.Request) -> httpx.Response:
            payload = {"id": "chat", "created": 0, "model": STUB_MODEL_NAME}
            if json.loads(request.content).get("stream"):
                delta = {"role": "assistant", "content": "first"}
                payload["choices"] = [
                    {"index": 0, "delta": delta, "finish_reason": None}
                ]
                return httpx.Response(
                    200, text=f"data: {json.dumps(payload)}\n\ndata: [DONE]\n\n"
                )
            message = {"role": "assistant", "content": "second"}
            payload["choices"] = [
                {"index": 0, "message": message, "finish_reason": "stop"}
            ]
            return httpx.Response(200, json=payload)

        monkeypatch.setattr(
            _async_client,
            "get_async_session",
            lambda: httpx.AsyncClient(transport=httpx.MockTransport(respond)),
        )
        llm = HuggingFaceInferenceAPI(
            model_name="https://example.org/v1", token="test", provider="hf-inference"
        )
        messages = [ChatMessage(content="Hello")]
        try:
            stream = await llm.astream_chat(messages)
            assert [part.delta async for part in stream] == ["first"]
            assert (await llm.achat(messages)).message.content == "second"
        finally:
            await llm._async_client.close()

    @pytest.mark.asyncio
    async def test_astream_chat_recreates_closed_client_and_supports_achat(
        self, hf_inference_api: HuggingFaceInferenceAPI
    ) -> None:
        first_client = MagicMock()
        first_client.close = AsyncMock()
        chunk = MagicMock()
        chunk.choices[0].finish_reason = "stop"

        async def stream():
            yield chunk

        first_client.chat_completion = AsyncMock(return_value=stream())
        second_client = MagicMock()
        chat_output = MagicMock()
        chat_output.choices[0].message.content = "hello again"
        chat_output.choices[0].message.tool_calls = []
        second_client.chat_completion = AsyncMock(return_value=chat_output)

        with patch(
            "llama_index.llms.huggingface_api.base.AsyncInferenceClient",
            return_value=second_client,
        ):
            hf_inference_api._async_client = first_client
            response_stream = await hf_inference_api.astream_chat(
                [ChatMessage(content="hello")]
            )
            async for _ in response_stream:
                pass

            response = await hf_inference_api.achat(
                [ChatMessage(content="hello again")]
            )

        first_client.close.assert_awaited_once()
        second_client.chat_completion.assert_awaited_once()
        assert response.message.content == "hello again"
        assert hf_inference_api._async_client is second_client

    @pytest.mark.asyncio
    async def test_astream_complete_recreates_closed_client(
        self, hf_inference_api: HuggingFaceInferenceAPI
    ) -> None:
        hf_inference_api.task = "text-generation"
        first_client = MagicMock()
        first_client.close = AsyncMock()

        async def stream():
            yield "hi"

        first_client.text_generation = AsyncMock(return_value=stream())
        second_client = MagicMock()
        with patch(
            "llama_index.llms.huggingface_api.base.AsyncInferenceClient",
            return_value=second_client,
        ):
            hf_inference_api._async_client = first_client
            response_stream = await hf_inference_api.astream_complete("hello")
            async for _ in response_stream:
                pass

        first_client.close.assert_awaited_once()
        assert hf_inference_api._async_client is second_client

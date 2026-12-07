import pytest

from llama_index.core.base.llms.generic_utils import (
    astream_chat_response_to_completion_response,
    astream_completion_response_to_chat_response,
    async_stream_completion_response_to_chat_response,
    chat_response_to_completion_response,
    completion_response_to_chat_response,
    stream_chat_response_to_completion_response,
    stream_completion_response_to_chat_response,
)
from llama_index.core.base.llms.types import (
    ChatMessage,
    ChatResponse,
    CompletionResponse,
    LogProb,
)


@pytest.fixture(params=[None, [[LogProb(token="answer", logprob=-0.25, bytes=[97])]]])
def logprobs(request):
    return request.param


def test_nonstream_conversions_preserve_logprobs(logprobs) -> None:
    completion = CompletionResponse(text="answer", logprobs=logprobs)
    chat = completion_response_to_chat_response(completion)
    assert chat.logprobs == logprobs
    restored = chat_response_to_completion_response(chat)
    assert restored.logprobs == logprobs
    assert restored.text == completion.text


@pytest.mark.parametrize(
    ("source_type", "converter"),
    [
        (CompletionResponse, stream_completion_response_to_chat_response),
        (ChatResponse, stream_chat_response_to_completion_response),
    ],
)
def test_stream_conversions_preserve_logprobs(source_type, converter, logprobs) -> None:
    payload = (
        {"text": "answer"}
        if source_type is CompletionResponse
        else {"message": ChatMessage(content="answer")}
    )
    source = source_type(**payload, delta="wer", logprobs=logprobs)

    converted = list(converter(iter([source])))

    assert len(converted) == 1
    assert converted[0].logprobs == logprobs
    assert converted[0].delta == "wer"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source_type", "converter"),
    [
        (CompletionResponse, astream_completion_response_to_chat_response),
        (CompletionResponse, async_stream_completion_response_to_chat_response),
        (ChatResponse, astream_chat_response_to_completion_response),
    ],
)
async def test_async_stream_conversions_preserve_logprobs(
    source_type, converter, logprobs
) -> None:
    payload = (
        {"text": "answer"}
        if source_type is CompletionResponse
        else {"message": ChatMessage(content="answer")}
    )
    source = source_type(**payload, delta="wer", logprobs=logprobs)

    async def responses():
        yield source

    converted = [response async for response in converter(responses())]

    assert len(converted) == 1
    assert converted[0].logprobs == logprobs
    assert converted[0].delta == "wer"

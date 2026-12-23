"""Test LLM program."""

import asyncio
import json
from typing import Any, List
from unittest.mock import MagicMock

import pytest

from llama_index.core.base.llms.types import (
    ChatMessage,
    ChatResponse,
    CompletionResponse,
    LLMMetadata,
    MessageRole,
)
from llama_index.core.bridge.pydantic import BaseModel
from llama_index.core.llms import CustomLLM
from llama_index.core.llms.callbacks import llm_completion_callback
from llama_index.core.output_parsers.pydantic import PydanticOutputParser
from llama_index.core.program.llm_program import LLMTextCompletionProgram
from llama_index.core.prompts import ChatPromptTemplate, PromptTemplate


class MockLLM(MagicMock):
    def complete(self, prompt: str) -> CompletionResponse:
        test_object = {"hello": "world"}
        text = json.dumps(test_object)
        return CompletionResponse(text=text)

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata()


class MockChatLLM(MagicMock):
    def chat(self, prompt: str) -> ChatResponse:
        test_object = {"hello": "chat"}
        text = json.dumps(test_object)
        return ChatResponse(
            message=ChatMessage(role=MessageRole.ASSISTANT, content=text)
        )

    @property
    def metadata(self) -> LLMMetadata:
        metadata = LLMMetadata()
        metadata.is_chat_model = True
        return metadata


class TestModel(BaseModel):
    __test__ = False
    hello: str


def test_llm_program() -> None:
    """Test LLM program."""
    output_parser = PydanticOutputParser(output_cls=TestModel)
    llm_program = LLMTextCompletionProgram.from_defaults(
        output_parser=output_parser,
        prompt_template_str="This is a test prompt with a {test_input}.",
        llm=MockLLM(),
    )
    # mock llm
    obj_output = llm_program(test_input="hello")
    assert isinstance(obj_output, TestModel)
    assert obj_output.hello == "world"


def test_llm_program_with_messages() -> None:
    """Test LLM program."""
    messages = [ChatMessage(role=MessageRole.USER, content="Test")]
    prompt = ChatPromptTemplate(message_templates=messages)
    output_parser = PydanticOutputParser(output_cls=TestModel)
    llm_program = LLMTextCompletionProgram.from_defaults(
        output_parser=output_parser,
        prompt=prompt,
        llm=MockLLM(),
    )
    # mock llm
    obj_output = llm_program()
    assert isinstance(obj_output, TestModel)
    assert obj_output.hello == "world"


def test_llm_program_with_messages_and_chat() -> None:
    """Test LLM program."""
    messages = [ChatMessage(role=MessageRole.USER, content="Test")]
    prompt = ChatPromptTemplate(message_templates=messages)
    output_parser = PydanticOutputParser(output_cls=TestModel)
    llm_program = LLMTextCompletionProgram.from_defaults(
        output_parser=output_parser,
        prompt=prompt,
        llm=MockChatLLM(),
    )
    # mock llm
    obj_output = llm_program()
    assert isinstance(obj_output, TestModel)
    assert obj_output.hello == "chat"


# Streaming structured output when the model wraps its JSON in a Markdown
# fence or puts a sentence before it (issue #23981).


class Reading(BaseModel):
    gauge: str
    celsius: int


class Batch(BaseModel):
    items: List[Reading]


FENCED = '```json\n{"items": [{"gauge": "T17", "celsius": 23}, {"gauge": "T42", "celsius": 8}]}\n```'
PROSE = 'Here are the readings:\n{"items": [{"gauge": "T17", "celsius": 23}, {"gauge": "T42", "celsius": 8}]}'
FENCED_THEN_PROSE = FENCED + "\nLet me know if you need anything else."
PLAIN = '{"items": [{"gauge": "T17", "celsius": 23}, {"gauge": "T42", "celsius": 8}]}'
EXPECTED = Batch(
    items=[Reading(gauge="T17", celsius=23), Reading(gauge="T42", celsius=8)]
)


class ChunkedLLM(CustomLLM):
    """Returns a fixed reply, streamed in small chunks."""

    reply: str
    step: int = 5
    is_chat_model: bool = False

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(is_chat_model=self.is_chat_model)

    @llm_completion_callback()
    def complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponse:
        return CompletionResponse(text=self.reply)

    @llm_completion_callback()
    def stream_complete(self, prompt: str, formatted: bool = False, **kwargs: Any):
        def gen():
            for end in range(self.step, len(self.reply) + self.step, self.step):
                end = min(end, len(self.reply))
                yield CompletionResponse(
                    text=self.reply[:end], delta=self.reply[end - self.step : end]
                )

        return gen()


PROMPT = PromptTemplate("Extract the readings: {notes}")


@pytest.mark.parametrize("reply", [FENCED, PROSE, FENCED_THEN_PROSE, PLAIN])
@pytest.mark.parametrize("step", [1, 5, 7])
@pytest.mark.parametrize("is_chat_model", [False, True])
def test_stream_structured_predict_matches_non_streaming(
    reply: str, step: int, is_chat_model: bool
) -> None:
    llm = ChunkedLLM(reply=reply, step=step, is_chat_model=is_chat_model)
    assert llm.structured_predict(Batch, PROMPT, notes="x") == EXPECTED
    final = None
    for final in llm.stream_structured_predict(Batch, PROMPT, notes="x"):
        pass
    assert final == EXPECTED


@pytest.mark.parametrize("reply", [FENCED, PROSE])
def test_astream_structured_predict_handles_fence_and_prose(reply: str) -> None:
    llm = ChunkedLLM(reply=reply, step=7)

    async def run() -> Any:
        final = None
        async for final in await llm.astream_structured_predict(
            Batch, PROMPT, notes="x"
        ):
            pass
        return final

    assert asyncio.run(run()) == EXPECTED


def test_text_program_stream_call_fills_fields_before_the_end() -> None:
    """Partial objects show up while the fenced reply is still streaming."""
    program = LLMTextCompletionProgram.from_defaults(
        output_cls=Reading,
        prompt=PROMPT,
        llm=ChunkedLLM(reply='```json\n{"gauge": "T17", "celsius": 23}\n```', step=3),
    )
    partials = list(program.stream_call(notes="x"))
    assert partials[-1] == Reading(gauge="T17", celsius=23)
    assert any(p.gauge and getattr(p, "celsius", None) is None for p in partials[:-1])


def test_text_program_stream_call_keeps_backticks_inside_values() -> None:
    reply = '```json\n{"gauge": "use ```code``` here", "celsius": 3}\n```'
    program = LLMTextCompletionProgram.from_defaults(
        output_cls=Reading,
        prompt=PROMPT,
        llm=ChunkedLLM(reply=reply, step=4),
    )
    *_, final = program.stream_call(notes="x")
    assert final == Reading(gauge="use ```code``` here", celsius=3)


def test_text_program_stream_call_keeps_trailing_backticks_of_a_partial_value() -> None:
    reply = '```json\n{"gauge": "keep ```json and ```", "celsius": 3}\n```'
    program = LLMTextCompletionProgram.from_defaults(
        output_cls=Reading,
        prompt=PROMPT,
        llm=ChunkedLLM(reply=reply, step=1),
    )
    partials = list(program.stream_call(notes="x"))
    assert any(p.gauge == "keep ```" for p in partials)
    assert partials[-1] == Reading(gauge="keep ```json and ```", celsius=3)


# Text after the JSON object, which can arrive in the same chunk as the
# closing brace.
TRAILING_PROSE = "Here you go:\n" + PLAIN + "\nHope this helps."
PLAIN_THEN_PROSE = PLAIN + "\nHope this helps."
FENCED_THEN_CODE_BLOCK = (
    FENCED + "\nTo load it:\n```python\nimport json\nprint(json.loads(s))\n```"
)
FENCED_THEN_BACKTICKS_IN_PROSE = FENCED + "\nWrap it in ``` if you paste it."


@pytest.mark.parametrize(
    "reply",
    [
        TRAILING_PROSE,
        PLAIN_THEN_PROSE,
        FENCED_THEN_CODE_BLOCK,
        FENCED_THEN_BACKTICKS_IN_PROSE,
    ],
)
@pytest.mark.parametrize("step", [1, 7, 40, None])
@pytest.mark.parametrize("is_chat_model", [False, True])
def test_stream_structured_predict_ignores_text_after_the_json(
    reply: str, step: Any, is_chat_model: bool
) -> None:
    llm = ChunkedLLM(reply=reply, step=step or len(reply), is_chat_model=is_chat_model)
    assert llm.structured_predict(Batch, PROMPT, notes="x") == EXPECTED
    final = None
    for final in llm.stream_structured_predict(Batch, PROMPT, notes="x"):
        pass
    assert final == EXPECTED


@pytest.mark.parametrize(
    "reply",
    [
        FENCED + "\nUse {key} placeholders, or ``` fences {}.",
        "Result:\n" + PLAIN + "\nThat's all } folks.",
    ],
)
@pytest.mark.parametrize("step", [1, 40, None])
def test_stream_structured_predict_ignores_braces_after_the_json(
    reply: str, step: Any
) -> None:
    llm = ChunkedLLM(reply=reply, step=step or len(reply))
    final = None
    for final in llm.stream_structured_predict(Batch, PROMPT, notes="x"):
        pass
    assert final == EXPECTED


def test_text_program_stream_call_keeps_braces_and_quotes_inside_values() -> None:
    reply = '```json\n{"gauge": "a } and \\" and { here", "celsius": 3}\n```\nDone.'
    program = LLMTextCompletionProgram.from_defaults(
        output_cls=Reading,
        prompt=PROMPT,
        llm=ChunkedLLM(reply=reply, step=len(reply)),
    )
    *_, final = program.stream_call(notes="x")
    assert final == Reading(gauge='a } and " and { here', celsius=3)

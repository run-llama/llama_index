import asyncio
from types import SimpleNamespace
from typing import Any, AsyncGenerator, Generator
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import BaseModel

from llama_index.core.prompts import PromptTemplate

from llama_index.llms.google_genai import base as base_mod
from llama_index.llms.google_genai.base import GoogleGenAI


class FakeChat:
    def __init__(self, send_message_exc=None, stream_iter=None):
        self._send_message_exc = send_message_exc
        self._stream_iter = stream_iter

    def send_message(self, *_args, **_kwargs):
        if self._send_message_exc:
            raise self._send_message_exc
        return SimpleNamespace()

    def send_message_stream(self, *_args, **_kwargs):
        return self._stream_iter


class FakeAioChat:
    def __init__(self, send_message_exc=None, stream_aiter=None):
        self._send_message_exc = send_message_exc
        self._stream_aiter = stream_aiter

    async def send_message(self, *_args, **_kwargs):
        if self._send_message_exc:
            raise self._send_message_exc
        return SimpleNamespace()

    async def send_message_stream(self, *_args, **_kwargs):
        return self._stream_aiter


class FakeClient:
    def __init__(self, chat: FakeChat, aio_chat: FakeAioChat):
        self.chats = SimpleNamespace(create=lambda **_kwargs: chat)
        self.aio = SimpleNamespace(
            chats=SimpleNamespace(create=lambda **_kwargs: aio_chat)
        )


def _make_llm(file_mode="fileapi"):
    llm = GoogleGenAI.model_construct()
    object.__setattr__(llm, "model", "gemini-3-flash-preview")
    object.__setattr__(llm, "file_mode", file_mode)
    object.__setattr__(llm, "max_retries", 0)
    object.__setattr__(llm, "_generation_config", {})
    return llm


def test_chat_bubbles_up_cleanup_error_if_delete_fails(monkeypatch):
    """
    Test that if cleanup fails, the cleanup exception (RuntimeError) is raised.
    Note: In Python, if an exception occurs in 'finally', it supersedes
    any exception that occurred in 'try'.
    """

    async def fake_prepare_chat_params(*_args, **_kwargs):
        return "hello", {}, ["file1"]

    monkeypatch.setattr(base_mod, "prepare_chat_params", fake_prepare_chat_params)

    # 1. Force the model call to fail (ValueError)
    chat = FakeChat(send_message_exc=ValueError("boom"))
    aio_chat = FakeAioChat()
    llm = _make_llm(file_mode="fileapi")
    llm._client = FakeClient(chat=chat, aio_chat=aio_chat)

    # 2. Force delete to fail (RuntimeError)
    def fake_delete_uploaded_files(_names, _client):
        raise RuntimeError("delete failed")

    monkeypatch.setattr(base_mod, "delete_uploaded_files", fake_delete_uploaded_files)

    # 3. We expect the RuntimeError (cleanup failure) to be the one raised/visible
    with pytest.raises(RuntimeError, match="delete failed"):
        llm._chat([])


@pytest.mark.asyncio
async def test_achat_bubbles_up_cleanup_error_if_delete_fails(monkeypatch):
    async def fake_prepare_chat_params(*_args, **_kwargs):
        return "hello", {}, ["file1"]

    monkeypatch.setattr(base_mod, "prepare_chat_params", fake_prepare_chat_params)

    chat = FakeChat()
    aio_chat = FakeAioChat(send_message_exc=ValueError("boom"))
    llm = _make_llm(file_mode="fileapi")
    llm._client = FakeClient(chat=chat, aio_chat=aio_chat)

    async def fake_adelete_uploaded_files(_names, _client):
        raise RuntimeError("delete failed")

    monkeypatch.setattr(base_mod, "adelete_uploaded_files", fake_adelete_uploaded_files)

    with pytest.raises(RuntimeError, match="delete failed"):
        await llm._achat([])


def test_stream_chat_runs_cleanup(monkeypatch):
    async def fake_prepare_chat_params(*_args, **_kwargs):
        return "hello", {}, ["file1"]

    monkeypatch.setattr(base_mod, "prepare_chat_params", fake_prepare_chat_params)

    class Chunk:
        def __init__(self):
            part = SimpleNamespace(text="hi", thought=None)
            content = SimpleNamespace(parts=[part])
            cand = SimpleNamespace(content=content)
            self.candidates = [cand]

    stream_iter = iter([Chunk()])
    chat = FakeChat(stream_iter=stream_iter)
    aio_chat = FakeAioChat()
    llm = _make_llm(file_mode="fileapi")
    llm._client = FakeClient(chat=chat, aio_chat=aio_chat)

    monkeypatch.setattr(
        base_mod,
        "chat_from_gemini_response",
        lambda *_args, **_kwargs: SimpleNamespace(delta=None),
    )

    deleted = {"called": False}

    def fake_delete_uploaded_files(names, _client):
        assert names == ["file1"]
        deleted["called"] = True

    monkeypatch.setattr(base_mod, "delete_uploaded_files", fake_delete_uploaded_files)

    gen = llm._stream_chat([])
    _ = next(gen)
    with pytest.raises(StopIteration):
        next(gen)

    assert deleted["called"] is True


@pytest.mark.asyncio
async def test_astream_chat_runs_cleanup(monkeypatch):
    async def fake_prepare_chat_params(*_args, **_kwargs):
        return "hello", {}, ["file1"]

    monkeypatch.setattr(base_mod, "prepare_chat_params", fake_prepare_chat_params)

    class Chunk:
        def __init__(self):
            part = SimpleNamespace(text="hi", thought=None)
            content = SimpleNamespace(parts=[part])
            cand = SimpleNamespace(content=content)
            self.candidates = [cand]

    async def stream_aiter():
        yield Chunk()

    chat = FakeChat()
    aio_chat = FakeAioChat(stream_aiter=stream_aiter())
    llm = _make_llm(file_mode="fileapi")
    llm._client = FakeClient(chat=chat, aio_chat=aio_chat)

    monkeypatch.setattr(
        base_mod,
        "chat_from_gemini_response",
        lambda *_args, **_kwargs: SimpleNamespace(delta=None),
    )

    deleted = {"called": False}

    async def fake_adelete_uploaded_files(names, _client):
        assert names == ["file1"]
        deleted["called"] = True

    monkeypatch.setattr(base_mod, "adelete_uploaded_files", fake_adelete_uploaded_files)

    agen = await llm._astream_chat([])
    item = await agen.__anext__()
    assert item is not None

    with pytest.raises(StopAsyncIteration):
        await agen.__anext__()

    assert deleted["called"] is True


class StructuredAnswer(BaseModel):
    value: str


@pytest.fixture()
def structured_client(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    uploads: list[str] = []
    client = SimpleNamespace(
        uploads=uploads,
        models=MagicMock(),
        files=SimpleNamespace(delete=MagicMock()),
        aio=SimpleNamespace(
            models=MagicMock(),
            files=SimpleNamespace(delete=AsyncMock()),
        ),
    )

    async def convert(
        message: Any, file_mode: str, sdk_client: Any
    ) -> tuple[None, list[str]]:
        if file_mode == "inline":
            return None, []
        uploads.append("files/test-upload")
        return None, ["files/test-upload"]

    monkeypatch.setattr(base_mod, "chat_message_to_gemini", convert)
    return client


def assert_structured_cleanup(
    client: SimpleNamespace, use_async: bool, file_mode: str
) -> None:
    if file_mode == "inline":
        client.files.delete.assert_not_called()
        client.aio.files.delete.assert_not_awaited()
    elif use_async:
        client.aio.files.delete.assert_awaited_once_with(name="files/test-upload")
        client.files.delete.assert_not_called()
    else:
        client.files.delete.assert_called_once_with(name="files/test-upload")
        client.aio.files.delete.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("file_mode", ["fileapi", "hybrid", "inline"])
@pytest.mark.parametrize("fails", [False, True])
async def test_structured_predict_cleans_uploaded_files(
    structured_client: SimpleNamespace,
    use_async: bool,
    file_mode: str,
    fails: bool,
) -> None:
    llm = _make_llm(file_mode)
    llm._client = structured_client
    response = SimpleNamespace(parsed=StructuredAnswer(value="ok"))
    side_effect = ValueError("provider failed") if fails else None
    structured_client.models.generate_content = MagicMock(
        return_value=response, side_effect=side_effect
    )
    structured_client.aio.models.generate_content = AsyncMock(
        return_value=response, side_effect=side_effect
    )
    prompt = PromptTemplate("Return an answer.")

    async def predict() -> StructuredAnswer:
        if use_async:
            return await llm.astructured_predict(StructuredAnswer, prompt)
        # The sync entry converts messages using asyncio.run().
        return await asyncio.to_thread(llm.structured_predict, StructuredAnswer, prompt)

    if fails:
        with pytest.raises(ValueError, match="provider failed"):
            await predict()
    else:
        assert (await predict()).value == "ok"

    assert_structured_cleanup(structured_client, use_async, file_mode)


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("file_mode", ["fileapi", "hybrid", "inline"])
@pytest.mark.parametrize(
    "outcome",
    ["complete", "request_error", "iteration_error", "close", "close_unstarted"],
)
async def test_stream_structured_predict_cleans_uploaded_files(
    structured_client: SimpleNamespace,
    use_async: bool,
    file_mode: str,
    outcome: str,
) -> None:
    llm = _make_llm(file_mode)
    llm._client = structured_client
    chunk = SimpleNamespace(parsed=StructuredAnswer(value="ok"))

    def chunks() -> Generator[SimpleNamespace, None, None]:
        yield chunk
        if outcome == "iteration_error":
            raise ValueError("provider failed")

    async def async_chunks() -> AsyncGenerator[SimpleNamespace, None]:
        yield chunk
        if outcome == "iteration_error":
            raise ValueError("provider failed")

    side_effect = ValueError("provider failed") if outcome == "request_error" else None
    structured_client.models.generate_content_stream = MagicMock(
        return_value=chunks(), side_effect=side_effect
    )
    structured_client.aio.models.generate_content_stream = AsyncMock(
        return_value=async_chunks(), side_effect=side_effect
    )
    prompt = PromptTemplate("Return an answer.")

    if use_async:
        stream = await llm.astream_structured_predict(StructuredAnswer, prompt)
        if outcome == "close_unstarted":
            await stream.aclose()
        elif outcome == "request_error":
            with pytest.raises(ValueError, match="provider failed"):
                await anext(stream)
        else:
            assert (await anext(stream)).value == "ok"
            if outcome == "iteration_error":
                with pytest.raises(ValueError, match="provider failed"):
                    await anext(stream)
            elif outcome == "close":
                await stream.aclose()
            else:
                with pytest.raises(StopAsyncIteration):
                    await anext(stream)
    else:

        def _run_sync() -> None:
            stream = llm.stream_structured_predict(StructuredAnswer, prompt)
            if outcome == "close_unstarted":
                stream.close()
            elif outcome == "request_error":
                with pytest.raises(ValueError, match="provider failed"):
                    next(stream)
            else:
                assert next(stream).value == "ok"
                if outcome == "iteration_error":
                    with pytest.raises(ValueError, match="provider failed"):
                        next(stream)
                elif outcome == "close":
                    stream.close()
                else:
                    with pytest.raises(StopIteration):
                        next(stream)

        await asyncio.to_thread(_run_sync)

    if outcome == "close_unstarted":
        assert structured_client.uploads == []
        structured_client.files.delete.assert_not_called()
        structured_client.aio.files.delete.assert_not_awaited()
        structured_client.models.generate_content_stream.assert_not_called()
        structured_client.aio.models.generate_content_stream.assert_not_awaited()
    else:
        expected_uploads = [] if file_mode == "inline" else ["files/test-upload"]
        assert structured_client.uploads == expected_uploads
        assert_structured_cleanup(structured_client, use_async, file_mode)

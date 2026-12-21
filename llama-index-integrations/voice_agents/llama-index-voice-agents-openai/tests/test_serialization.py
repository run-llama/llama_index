import asyncio
import base64

import pytest
from pydantic import ValidationError

from llama_index.core.voice_agents import BaseVoiceAgentWebsocket
from llama_index.voice_agents.openai.base import DEFAULT_MODEL, OpenAIVoiceAgent
from llama_index.voice_agents.openai.types import (
    ConversationDeltaEvent,
    ConversationDoneEvent,
    ConversationSession,
    ConversationSessionUpdate,
)
from llama_index.voice_agents.openai.websocket import OpenAIVoiceAgentWebsocket


@pytest.fixture()
def session_json() -> dict:
    return {
        "type": "realtime",
        "output_modalities": ["audio"],
        "instructions": "You are a helpful assistant.",
        "audio": {
            "input": {
                "format": {"type": "audio/pcm", "rate": 24000},
                "transcription": {"model": "whisper-1"},
                "turn_detection": {
                    "type": "server_vad",
                    "threshold": 0.5,
                    "prefix_padding_ms": 300,
                    "silence_duration_ms": 500,
                    "create_response": True,
                },
            },
            "output": {
                "format": {"type": "audio/pcm", "rate": 24000},
                "voice": "sage",
                "speed": 1.1,
            },
        },
        "tools": [],
        "tool_choice": "auto",
        "max_output_tokens": "inf",
        "tracing": "auto",
    }


def test_serialization(session_json: dict) -> None:
    start_event = ConversationSessionUpdate(
        type_t="session.update",
        session=ConversationSession(),
    )
    assert start_event.model_dump(by_alias=True) == {
        "type": "session.update",
        "session": session_json,
    }


def test_legacy_session_fields_map_to_ga_shape() -> None:
    with pytest.warns(UserWarning, match="GA Realtime API has no temperature"):
        session = ConversationSession.model_validate(
            {
                "voice": "alloy",
                "speed": 1.25,
                "modalities": ["text", "audio"],
                "input_audio_transcription": {"model": "whisper-1"},
                "turn_detection": {
                    "type": "server_vad",
                    "threshold": 0.7,
                    "prefix_padding_ms": 200,
                    "silence_duration_ms": 600,
                    "create_response": False,
                },
                "max_response_output_tokens": 512,
                "input_audio_format": "pcm16",
                "temperature": 0.9,
            }
        )

    serialized = session.model_dump(by_alias=True)
    assert serialized["output_modalities"] == ["audio"]
    assert serialized["audio"]["input"] == {
        "format": {"type": "audio/pcm", "rate": 24000},
        "transcription": {"model": "whisper-1"},
        "turn_detection": {
            "type": "server_vad",
            "threshold": 0.7,
            "prefix_padding_ms": 200,
            "silence_duration_ms": 600,
            "create_response": False,
        },
    }
    assert serialized["audio"]["output"]["voice"] == "alloy"
    assert serialized["audio"]["output"]["speed"] == 1.25
    assert serialized["max_output_tokens"] == 512
    assert "temperature" not in serialized


def test_legacy_session_fields_map_with_audio_models() -> None:
    from llama_index.voice_agents.openai.types import (
        ConversationAudio,
        ConversationAudioOutput,
    )

    default_audio = ConversationSession.model_validate(
        {"audio": ConversationAudio(), "voice": "alloy"}
    )
    assert default_audio.audio.output.voice == "alloy"

    explicit_voice = ConversationSession.model_validate(
        {
            "audio": ConversationAudio(output=ConversationAudioOutput(voice="marin")),
            "voice": "alloy",
        }
    )
    assert explicit_voice.audio.output.voice == "marin"


def test_noise_reduction_serialization() -> None:
    session = ConversationSession.model_validate(
        {"audio": {"input": {"noise_reduction": {"type": "near_field"}}}}
    )

    assert session.model_dump(by_alias=True)["audio"]["input"]["noise_reduction"] == {
        "type": "near_field"
    }


def test_session_type_alias_is_accepted() -> None:
    session = ConversationSession.model_validate({"type": "realtime"})

    assert session.type_t == "realtime"
    assert session.model_dump(by_alias=True)["type"] == "realtime"


def test_session_type_alias_rejects_invalid_value() -> None:
    with pytest.raises(ValidationError):
        ConversationSession.model_validate({"type": "not-realtime"})


def test_new_session_fields_win_over_legacy_fields() -> None:
    session = ConversationSession.model_validate(
        {
            "output_modalities": ["text"],
            "modalities": ["audio"],
            "max_output_tokens": 256,
            "max_response_output_tokens": 512,
            "audio": {
                "input": {
                    "format": {"type": "audio/pcmu"},
                    "transcription": {"model": "gpt-4o-mini-transcribe"},
                },
                "output": {
                    "format": {"type": "audio/pcma"},
                    "voice": "marin",
                    "speed": 0.9,
                },
            },
            "input_audio_format": "pcm16",
            "input_audio_transcription": {"model": "whisper-1"},
            "output_audio_format": "pcm16",
            "voice": "sage",
            "speed": 1.1,
        }
    )
    serialized = session.model_dump(by_alias=True)

    assert serialized["output_modalities"] == ["text"]
    assert serialized["max_output_tokens"] == 256
    assert serialized["audio"]["input"]["format"] == {"type": "audio/pcmu"}
    assert serialized["audio"]["input"]["transcription"] == {
        "model": "gpt-4o-mini-transcribe"
    }
    assert serialized["audio"]["output"] == {
        "format": {"type": "audio/pcma"},
        "voice": "marin",
        "speed": 0.9,
    }


class FakeWebsocket(BaseVoiceAgentWebsocket):
    def __init__(self) -> None:
        super().__init__(uri="wss://example.test/realtime")
        self.sent = []

    async def send(self, data) -> None:
        self.sent.append(data)

    async def close(self) -> None:
        pass


class FakeInterface:
    def __init__(self) -> None:
        self.received = []

    def receive(self, data: bytes) -> None:
        self.received.append(data)


def test_ga_delta_and_done_events() -> None:
    ws = FakeWebsocket()
    interface = FakeInterface()
    agent = OpenAIVoiceAgent(ws=ws, interface=interface)
    audio = b"realtime audio"

    async def handle_events() -> None:
        await agent.handle_message(
            {
                "type": "response.output_audio.delta",
                "delta": base64.b64encode(audio).decode(),
                "item_id": "audio-item",
            }
        )
        await agent.handle_message(
            {
                "type": "response.output_text.delta",
                "delta": "Hello",
                "item_id": "text-item",
            }
        )
        await agent.handle_message(
            {
                "type": "response.output_audio_transcript.delta",
                "delta": " world",
                "item_id": "audio-item",
            }
        )
        await agent.handle_message(
            {
                "type": "response.output_audio_transcript.done",
                "transcript": "Hello world",
                "item_id": "audio-item",
            }
        )
        await agent.handle_message(
            {
                "type": "response.output_text.done",
                "text": "Hello",
                "item_id": "text-item",
            }
        )
        await agent.handle_message(
            {
                "type": "response.output_audio.done",
                "item_id": "audio-item",
            }
        )

    asyncio.run(handle_events())

    assert interface.received == [audio]
    assert [event.type_t for event in agent.export_events()] == [
        "response.output_audio.delta",
        "response.output_text.delta",
        "response.output_audio_transcript.delta",
        "response.output_audio_transcript.done",
        "response.output_text.done",
        "response.output_audio.done",
    ]
    assert len(agent.export_messages()) == 3
    assert agent.export_messages()[1].blocks[0].text == "Hello"
    assert agent.export_messages()[2].blocks[0].text == " world"


def test_default_model_uri(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    agent = OpenAIVoiceAgent(api_key="test-key", interface=FakeInterface())

    assert DEFAULT_MODEL == "gpt-realtime-1.5"
    assert agent.ws.uri.endswith("?model=gpt-realtime-1.5")


def test_websocket_sends_only_authorization_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    socket = OpenAIVoiceAgentWebsocket(
        uri="wss://example.test/realtime",
        api_key="test-key",
    )
    captured_headers = {}

    class FakeConnection:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_value, traceback):
            return False

        async def recv(self):
            socket._stop_event.set()

        async def send(self, message):
            pass

    def fake_connect(uri, additional_headers):
        captured_headers.update(additional_headers)
        return FakeConnection()

    monkeypatch.setattr(
        "llama_index.voice_agents.openai.websocket.websockets.connect",
        fake_connect,
    )
    asyncio.run(socket._socket_loop())

    assert captured_headers == {"Authorization": "Bearer test-key"}


def test_deserialization() -> None:
    message = {"type_t": "response.text.delta", "delta": "Hello", "item_id": "msg_001"}
    assert ConversationDeltaEvent.model_validate(message) == ConversationDeltaEvent(
        type_t="response.text.delta", delta="Hello", item_id="msg_001"
    )
    message1 = {
        "type_t": "response.text.done",
        "text": "Hello world, this is a test!",
        "item_id": "msg_001",
    }
    assert ConversationDoneEvent.model_validate(message1) == ConversationDoneEvent(
        type_t="response.text.done",
        text="Hello world, this is a test!",
        item_id="msg_001",
    )
    message2 = {
        "type_t": "response.audio_transcript.done",
        "transcript": "Hello world, this is a test!",
        "item_id": "msg_001",
    }
    assert ConversationDoneEvent.model_validate(message2) == ConversationDoneEvent(
        type_t="response.audio_transcript.done",
        transcript="Hello world, this is a test!",
        item_id="msg_001",
    )

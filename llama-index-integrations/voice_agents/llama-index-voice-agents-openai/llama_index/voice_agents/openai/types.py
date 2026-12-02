import base64
import binascii
import json
import warnings

from typing import Union, List, Dict, Literal, Optional, Any, Mapping
from typing_extensions import Self
from pydantic import AliasChoices
from llama_index.core.voice_agents import BaseVoiceAgentEvent
from llama_index.core.bridge.pydantic import (
    BaseModel,
    Field,
    model_serializer,
    model_validator,
)


class ConversationVAD(BaseModel):
    type_t: str = Field(serialization_alias="type", default="server_vad")
    threshold: float = Field(default=0.5)
    prefix_padding_ms: int = Field(default=300)
    silence_duration_ms: int = Field(default=500)
    create_response: bool = Field(default=True)


class ParamPropertyDefinition(BaseModel):
    type: str


class ToolParameters(BaseModel):
    type: Literal["object"] = Field(default="object")
    properties: Dict[str, ParamPropertyDefinition]
    required: List[str]


class FunctionResultItem(BaseVoiceAgentEvent):
    call_id: str
    output: str


class ConversationTool(BaseModel):
    type: Literal["function"] = Field(default="function")
    name: str
    description: str
    parameters: ToolParameters


class SendFunctionItemEvent(BaseVoiceAgentEvent):
    item: FunctionResultItem


class ConversationAudioFormat(BaseModel):
    type: Literal["audio/pcm"] = Field(default="audio/pcm")
    rate: Literal[24000] = Field(default=24000)


class ConversationCompressedAudioFormat(BaseModel):
    type: Literal["audio/pcmu", "audio/pcma"]


AudioFormat = Union[ConversationAudioFormat, ConversationCompressedAudioFormat]


class ConversationNoiseReduction(BaseModel):
    type: Literal["near_field", "far_field"]


class ConversationAudioInput(BaseModel):
    format: AudioFormat = Field(default_factory=ConversationAudioFormat)
    transcription: Dict[str, str] = Field(default={"model": "whisper-1"})
    turn_detection: ConversationVAD = Field(default_factory=ConversationVAD)
    noise_reduction: Optional[ConversationNoiseReduction] = Field(default=None)

    @model_serializer(mode="wrap")
    def serialize_noise_reduction(self, handler: Any) -> Dict[str, Any]:
        values = handler(self)
        if self.noise_reduction is None:
            values.pop("noise_reduction", None)
        return values


class ConversationAudioOutput(BaseModel):
    format: AudioFormat = Field(default_factory=ConversationAudioFormat)
    voice: str = Field(default="sage")
    speed: float = Field(default=1.1)


class ConversationAudio(BaseModel):
    input: ConversationAudioInput = Field(default_factory=ConversationAudioInput)
    output: ConversationAudioOutput = Field(default_factory=ConversationAudioOutput)


class ConversationSession(BaseModel):
    type_t: Literal["realtime"] = Field(
        validation_alias=AliasChoices("type", "type_t"),
        serialization_alias="type",
        default="realtime",
    )
    output_modalities: List[Literal["audio", "text"]] = Field(
        default_factory=lambda: ["audio"], min_length=1, max_length=1
    )
    instructions: str = Field(default="You are a helpful assistant.")
    audio: ConversationAudio = Field(default_factory=ConversationAudio)
    tools: List[ConversationTool] = Field(
        default_factory=list,
    )
    tool_choice: Literal["auto", "none", "required"] = Field(default="auto")
    max_output_tokens: Union[Literal["inf"], int] = Field(
        default="inf",
        ge=1,
        le=4096,
    )
    tracing: Optional[Union[Literal["auto"], Dict]] = Field(default="auto")

    @model_validator(mode="before")
    @classmethod
    def map_legacy_fields(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data

        values = dict(data)
        if "temperature" in values:
            warnings.warn(
                "The GA Realtime API has no temperature parameter; ignoring it.",
                UserWarning,
                stacklevel=2,
            )
            values.pop("temperature")

        if "modalities" in values and "output_modalities" not in values:
            modalities = values.pop("modalities")
            values["output_modalities"] = ["audio" if "audio" in modalities else "text"]
        else:
            values.pop("modalities", None)

        if "max_response_output_tokens" in values and "max_output_tokens" not in values:
            values["max_output_tokens"] = values.pop("max_response_output_tokens")
        else:
            values.pop("max_response_output_tokens", None)

        def explicit_values(value: Any) -> Dict[str, Any]:
            if isinstance(value, BaseModel):
                return value.model_dump(exclude_unset=True, by_alias=False)
            return dict(value or {})

        # Map legacy flat fields into the nested GA audio shape.
        # Explicit GA audio values take precedence over their legacy equivalents.
        audio = explicit_values(values.get("audio"))
        audio_input = explicit_values(audio.get("input"))
        audio_output = explicit_values(audio.get("output"))

        for legacy, current in (
            ("input_audio_transcription", "transcription"),
            ("turn_detection", "turn_detection"),
        ):
            if legacy in values and current not in audio_input:
                audio_input[current] = values.pop(legacy)
            else:
                values.pop(legacy, None)

        for legacy in ("voice", "speed"):
            if legacy in values and legacy not in audio_output:
                audio_output[legacy] = values.pop(legacy)
            else:
                values.pop(legacy, None)

        formats = {
            "pcm16": {"type": "audio/pcm", "rate": 24000},
            "g711_ulaw": {"type": "audio/pcmu"},
            "g711_alaw": {"type": "audio/pcma"},
        }
        for legacy, target in (
            ("input_audio_format", audio_input),
            ("output_audio_format", audio_output),
        ):
            if legacy in values and "format" not in target:
                legacy_format = values.pop(legacy)
                target["format"] = formats.get(legacy_format, legacy_format)
            else:
                values.pop(legacy, None)

        if audio_input:
            audio["input"] = audio_input
        if audio_output:
            audio["output"] = audio_output
        if audio or "audio" in values:
            values["audio"] = audio
        return values


class ConversationSessionUpdate(BaseVoiceAgentEvent):
    session: ConversationSession


class ConversationInputEvent(BaseVoiceAgentEvent):
    audio: Union[bytes, str]

    @model_validator(mode="after")
    def validate_audio_input(self) -> Self:
        try:
            base64.b64decode(self.audio, validate=True)
        except binascii.Error:
            if isinstance(self.audio, bytes):
                self.audio = base64.b64encode(self.audio).decode("utf-8")
        return self


class FunctionCallDoneEvent(BaseVoiceAgentEvent):
    call_id: str
    name: Optional[str] = Field(default=None)
    arguments: Union[str, Dict[str, Any]]
    item_id: str

    @model_validator(mode="after")
    def validate_arguments(self) -> Self:
        try:
            self.arguments = json.loads(self.arguments)
        except json.JSONDecodeError:
            raise ValueError("arguments are non-serializable")
        return self


class ConversationDeltaEvent(BaseVoiceAgentEvent):
    delta: Union[str, bytes]
    item_id: str


class ConversationDoneEvent(BaseVoiceAgentEvent):
    item_id: str
    text: Optional[str] = Field(
        default=None,
    )
    transcript: Optional[str] = Field(
        default=None,
    )

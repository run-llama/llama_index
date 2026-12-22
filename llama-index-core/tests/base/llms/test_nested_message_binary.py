import json

import pytest

from llama_index.core.base.llms.types import ChatMessage
from llama_index.core.bridge.pydantic import BaseModel
from llama_index.core.memory import ChatMemoryBuffer


class BinaryPayload(BaseModel):
    data: bytes


@pytest.mark.parametrize("container", ["model", "tuple", "list", "dict"])
def test_nested_binary_metadata_is_base64_encoded(container):
    raw = b"\xff\x00"
    payload = {
        "model": BinaryPayload(data=raw),
        "tuple": (raw,),
        "list": [raw],
        "dict": {"data": raw},
    }[container]
    message = ChatMessage(content="tool result", additional_kwargs={"payload": payload})

    serialized = json.loads(message.model_dump_json())["additional_kwargs"]["payload"]

    expected = {"data": "/wA="} if container in {"model", "dict"} else ["/wA="]
    assert serialized == expected
    assert message.additional_kwargs["payload"] is payload


def test_chat_memory_serializes_binary_fields_inside_models():
    message = ChatMessage(
        content="tool result",
        additional_kwargs={"payload": BinaryPayload(data=b"\xff\x00")},
    )
    memory = ChatMemoryBuffer.from_defaults(chat_history=[message], token_limit=100)

    restored = ChatMemoryBuffer.from_string(memory.to_string())

    assert restored.get_all()[0].additional_kwargs == {"payload": {"data": "/wA="}}

import pytest
from pydantic import RootModel

from llama_index.core.bridge.pydantic import BaseModel
from llama_index.core.output_parsers.pydantic import PydanticOutputParser


class Answer(BaseModel):
    text: str


@pytest.mark.parametrize("wrapper", ["{}", "```json\n{}\n```", "Result:\n{}\nDone."])
@pytest.mark.parametrize(
    ("output_cls", "payload", "expected"),
    [
        (RootModel[list[int]], "[1, 2]", [1, 2]),
        (RootModel[list[int]], "[]", []),
        (
            RootModel[list[Answer]],
            '[{"text": "first"}, {"text": "second"}]',
            [Answer(text="first"), Answer(text="second")],
        ),
    ],
)
def test_root_array_keeps_the_outer_json_array(output_cls, payload, expected, wrapper):
    parser = PydanticOutputParser(output_cls=output_cls)

    result = parser.parse(wrapper.format(payload))

    assert isinstance(result, output_cls)
    assert result.root == expected


def test_regular_model_keeps_object_extraction():
    parser = PydanticOutputParser(output_cls=Answer)

    assert parser.parse('Result: {"text": "answer"}') == Answer(text="answer")

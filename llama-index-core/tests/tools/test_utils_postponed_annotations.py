"""Test create_schema_from_function when annotations are strings (PEP 563)."""

from __future__ import annotations

import datetime as dt
from functools import cache, partial
from typing import TYPE_CHECKING, Annotated, Any, Callable, List, Literal, Optional

import pytest

from llama_index.core.bridge.pydantic import BaseModel, Field
from llama_index.core.tools import FunctionTool
from llama_index.core.tools.utils import create_schema_from_function

if TYPE_CHECKING:
    from decimal import Decimal


class Item(BaseModel):
    name: str


class Client:
    """A type that pydantic can't build a schema for."""


def add_item(item: Item, tags: Optional[List[Item]] = None) -> str:
    return item.name


def test_function_tool_schema_with_nested_model() -> None:
    schema = FunctionTool.from_defaults(add_item).metadata.get_parameters_dict()

    assert schema["properties"]["item"] == {"$ref": "#/$defs/Item"}
    assert schema["$defs"]["Item"]["properties"]["name"]["type"] == "string"
    assert schema["required"] == ["item"]


def test_annotated_metadata_and_date_format_are_kept() -> None:
    def fn(
        count: Annotated[int, "How many"],
        unit: Annotated[Literal["kg", "lb"], Field(description="Unit")],
        day: dt.date,
    ) -> None:
        pass

    properties = create_schema_from_function("TestSchema", fn).model_json_schema()[
        "properties"
    ]

    assert properties["count"]["type"] == "integer"
    assert properties["count"]["description"] == "How many"
    assert properties["unit"]["enum"] == ["kg", "lb"]
    assert properties["unit"]["description"] == "Unit"
    assert properties["day"]["format"] == "date"


@pytest.mark.parametrize("wrap", [cache, partial])
def test_wrapped_function(wrap: Callable[..., Any]) -> None:
    schema = create_schema_from_function("TestSchema", wrap(add_item))

    assert schema.model_json_schema()["properties"]["item"] == {"$ref": "#/$defs/Item"}


def test_type_checking_only_names_do_not_affect_other_params() -> None:
    def fn(item: Item, price: Decimal) -> Decimal:
        return price

    schema = create_schema_from_function("TestSchema", fn, ignore_fields=["price"])

    assert schema.model_json_schema()["properties"] == {
        "item": {"$ref": "#/$defs/Item"}
    }


def unsupported_type(client: Optional[Client] = None) -> str:
    return "ran"


def type_checking_only_type(price: Optional[Decimal] = None) -> str:
    return "ran"


@pytest.mark.parametrize("fn", [unsupported_type, type_checking_only_type])
def test_tool_without_a_usable_schema_can_still_be_called(
    fn: Callable[..., str],
) -> None:
    assert FunctionTool.from_defaults(fn).call().raw_output == "ran"

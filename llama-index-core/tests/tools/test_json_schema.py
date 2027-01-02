"""Tests for JsonSchemaToPydantic — JSON Schema -> Pydantic model conversion."""

from typing import Dict, Any, Literal, get_args

import pytest
from llama_index.core.bridge.pydantic import BaseModel, ValidationError
from llama_index.core.tools import JsonSchemaToPydantic

# Shaped like a real tool inputSchema: a $ref to a nested model, an array,
# an enum, and an optional (anyOf + null) field.
TOOL_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"$ref": "#/$defs/PersonName"},
        "tags": {"type": "array", "items": {"type": "string"}},
        "color": {"enum": ["red", "green", "blue"]},
        "note": {"anyOf": [{"type": "string"}, {"type": "null"}]},
    },
    "required": ["name", "color"],
    "$defs": {
        "PersonName": {
            "type": "object",
            "properties": {
                "first": {"type": "string"},
                "last": {"type": "string"},
            },
            "required": ["first"],
        }
    },
}


def test_basic_model_construction() -> None:
    converter = JsonSchemaToPydantic()
    model = converter.create_model_from_json_schema(TOOL_SCHEMA, "Tool_Schema")

    assert issubclass(model, BaseModel)
    assert set(model.model_fields) == {"name", "tags", "color", "note"}

    # required vs optional
    assert model.model_fields["name"].is_required()
    assert model.model_fields["color"].is_required()
    assert not model.model_fields["note"].is_required()


def test_nested_ref_resolves_to_a_submodel() -> None:
    converter = JsonSchemaToPydantic()
    model = converter.create_model_from_json_schema(TOOL_SCHEMA, "Tool_Schema")

    name_type = model.model_fields["name"].annotation
    assert isinstance(name_type, type) and issubclass(name_type, BaseModel)
    assert set(name_type.model_fields) == {"first", "last"}
    # The submodel is also cached under its $defs name.
    assert "PersonName" in converter.properties_cache


def test_array_items_are_typed() -> None:
    converter = JsonSchemaToPydantic()
    model = converter.create_model_from_json_schema(TOOL_SCHEMA, "Tool_Schema")
    # tags isn't required, so its annotation is Optional[List[str]]; unwrap
    # the Optional and check the list item type.
    tags_type = model.model_fields["tags"].annotation
    list_type = next(a for a in get_args(tags_type) if a is not type(None))
    assert get_args(list_type) == (str,)


def test_remove_model_fields() -> None:
    converter = JsonSchemaToPydantic()
    model = converter.create_model_from_json_schema(TOOL_SCHEMA, "Tool_Schema")
    trimmed = converter.remove_model_fields(model, {"note", "tags"}, "Tool_Schema")
    assert set(trimmed.model_fields) == {"name", "color"}


def test_enum_resolves_to_literal() -> None:
    """
    Regression coverage carried over from
    https://github.com/run-llama/llama_index/issues/20109 — enum entries in
    anyOf schemas must resolve to Literal types, not fall through to str.
    """
    converter = JsonSchemaToPydantic()

    assert (
        converter._resolve_union_option({"enum": ["red", "green", "blue"]}, {})
        == Literal["red", "green", "blue"]
    )

    resolved = converter._resolve_union_type(
        {"anyOf": [{"enum": ["a", "b"]}, {"type": "null"}]}, {}
    )
    args = get_args(resolved)
    assert type(None) in args
    assert Literal["a", "b"] in args


def test_additional_properties_variants() -> None:
    converter = JsonSchemaToPydantic()

    schema_false = {"type": "object", "additionalProperties": False}
    assert not converter._is_simple_object(schema_false)
    assert converter._create_dict_type(schema_false, {}) == Dict[str, Any]

    schema_typed = {"type": "object", "additionalProperties": {"type": "string"}}
    assert converter._is_simple_object(schema_typed)
    assert converter._create_dict_type(schema_typed, {}) == Dict[str, str]


def test_json_schema_round_trip_defaults() -> None:
    """Optional field with a default keeps the default."""
    schema = {
        "type": "object",
        "properties": {
            "limit": {"type": "integer", "default": 10},
        },
    }
    model = JsonSchemaToPydantic().create_model_from_json_schema(schema, "M")
    assert model().limit == 10


def test_remove_model_fields_preserves_descriptions() -> None:
    """Surviving fields keep description, default, and requiredness."""
    from llama_index.core.bridge.pydantic import Field, create_model

    converter = JsonSchemaToPydantic()
    model = create_model(
        "Tool_Schema",
        a=(float, Field(..., description="First addend")),
        b=(float, Field(..., description="Second addend")),
        mode=(str, Field("fast", description="Rounding mode")),
    )
    trimmed = converter.remove_model_fields(model, {"a"}, "Tool_Schema")
    props = trimmed.model_json_schema()["properties"]

    assert props["b"]["description"] == "Second addend"
    assert props["mode"]["description"] == "Rounding mode"
    assert props["mode"]["default"] == "fast"
    assert trimmed.model_json_schema()["required"] == ["b"]


def test_defs_name_collision_across_calls() -> None:
    """Two schemas that reuse a $defs name with different shapes must not collide."""
    conv = JsonSchemaToPydantic()
    a = {
        "type": "object",
        "properties": {"item": {"$ref": "#/$defs/Item"}},
        "required": ["item"],
        "$defs": {
            "Item": {
                "type": "object",
                "properties": {"weight_kg": {"type": "number"}},
                "required": ["weight_kg"],
            }
        },
    }
    b = {
        "type": "object",
        "properties": {"item": {"$ref": "#/$defs/Item"}},
        "required": ["item"],
        "$defs": {
            "Item": {
                "type": "object",
                "properties": {"color": {"type": "string"}},
                "required": ["color"],
            }
        },
    }
    ma = conv.create_model_from_json_schema(a, "toolA_Schema")
    mb = conv.create_model_from_json_schema(b, "toolB_Schema")
    assert set(ma.model_fields["item"].annotation.model_fields) == {"weight_kg"}
    assert set(mb.model_fields["item"].annotation.model_fields) == {"color"}


def test_recursive_model_definition() -> None:
    """A $defs model that refers to itself must build and validate at every level."""
    schema = {
        "type": "object",
        "properties": {"root": {"$ref": "#/$defs/Tree[str]"}},
        "required": ["root"],
        "$defs": {
            "Tree[str]": {
                "type": "object",
                "properties": {
                    "value": {"type": "string"},
                    "parent": {"$ref": "#/$defs/Tree[str]"},
                    "children": {
                        "type": "array",
                        "items": {"$ref": "#/$defs/Tree[str]"},
                    },
                },
                "required": ["value"],
            }
        },
    }
    converter = JsonSchemaToPydantic()
    model = converter.create_model_from_json_schema(schema, "Tool_Schema")
    trimmed = converter.remove_model_fields(model, set(), "Tool_Schema")

    for m in (model, trimmed):
        root = m(root={"value": "a", "children": [{"value": "b"}]}).root
        assert type(root.children[0]) is type(root)
        with pytest.raises(ValidationError):
            m(root={"value": "a", "children": [{"no_value": 1}]})
        assert m.model_json_schema()["$defs"]


def test_mutually_recursive_definitions() -> None:
    schema = {
        "type": "object",
        "properties": {"a": {"$ref": "#/$defs/A"}},
        "required": ["a"],
        "$defs": {
            "A": {"type": "object", "properties": {"b": {"$ref": "#/$defs/B"}}},
            "B": {"type": "object", "properties": {"a": {"$ref": "#/$defs/A"}}},
        },
    }
    model = JsonSchemaToPydantic().create_model_from_json_schema(schema, "M")
    parsed = model(a={"b": {"a": {"b": None}}})
    assert type(parsed.a.b.a) is type(parsed.a)


def test_recursive_alias_definition() -> None:
    """A recursive alias, such as a JSON value, falls back to Any where it recurses."""
    schema = {
        "type": "object",
        "properties": {"data": {"$ref": "#/$defs/JsonValue"}},
        "required": ["data"],
        "$defs": {
            "JsonValue": {
                "anyOf": [
                    {"type": "string"},
                    {"type": "array", "items": {"$ref": "#/$defs/JsonValue"}},
                ]
            }
        },
    }
    model = JsonSchemaToPydantic().create_model_from_json_schema(schema, "M")
    assert model(data=["a", ["b"]]).data == ["a", ["b"]]


def test_ref_to_alias_definition() -> None:
    """A $ref to a list, dict or union in $defs resolves to that type, not a model."""
    schema = {
        "type": "object",
        "properties": {"ids": {"$ref": "#/$defs/Ids"}},
        "required": ["ids"],
        "$defs": {"Ids": {"type": "array", "items": {"type": "integer"}}},
    }
    model = JsonSchemaToPydantic().create_model_from_json_schema(schema, "M")
    assert model(ids=[1, 2]).ids == [1, 2]


def test_ref_to_enum_definition() -> None:
    """Pydantic puts a shared Enum in $defs; fields must still accept its plain values."""
    schema = {
        "type": "object",
        "properties": {
            "color": {"$ref": "#/$defs/Color"},
            "fallback": {"anyOf": [{"$ref": "#/$defs/Color"}, {"type": "null"}]},
        },
        "required": ["color"],
        "$defs": {"Color": {"enum": ["red", "blue"], "type": "string"}},
    }
    model = JsonSchemaToPydantic().create_model_from_json_schema(schema, "M")
    assert model(color="red", fallback="blue").color == "red"
    with pytest.raises(ValidationError):
        model(color="green")


def test_model_name_matching_a_definition() -> None:
    """The requested model must not be confused with a $defs entry of the same name."""
    schema = {
        "type": "object",
        "properties": {"start": {"$ref": "#/$defs/Point"}},
        "required": ["start"],
        "$defs": {
            "Point": {"type": "object", "properties": {"x": {"type": "integer"}}}
        },
    }
    model = JsonSchemaToPydantic().create_model_from_json_schema(schema, "Point")
    assert model(start={"x": 1}).start.x == 1

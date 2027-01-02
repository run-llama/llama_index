"""
Convert a JSON Schema (e.g. a tool's input schema) into a Pydantic model.

The inverse-input twin of ``create_schema_from_function``: that utility builds a
model from a Python function signature, this one builds a model from a JSON
Schema dictionary — such as the ``inputSchema`` of an MCP tool definition or any
other tool-calling schema obtained without a Python callable.
"""

from typing import (
    Any,
    Callable,
    Dict,
    ForwardRef,
    List,
    Literal,
    Optional,
    Set,
    Type,
    Union,
)

from llama_index.core.bridge.pydantic import BaseModel, Field, create_model

# Map JSON Schema types to Python types
json_type_mapping: Dict[str, Type] = {
    "string": str,
    "number": float,
    "integer": int,
    "boolean": bool,
    "object": Dict,
    "array": List,
}


class JsonSchemaToPydantic:
    """
    Convert JSON Schemas into Pydantic models.

    Handles ``$defs``/``$ref`` references (cached in
    ``properties_cache``), ``anyOf`` unions, ``enum`` -> ``Literal``,
    typed arrays and dict-like objects, and required/optional fields
    with defaults::

        from llama_index.core.tools import JsonSchemaToPydantic

        converter = JsonSchemaToPydantic()
        model = converter.create_model_from_json_schema(
            tool.inputSchema, model_name=f"{tool.name}_Schema"
        )

    The cache is reset on every conversion, so one instance can convert
    unrelated schemas that reuse the same ``$defs`` names.
    """

    def __init__(self) -> None:
        self.properties_cache: Dict[str, Type[BaseModel]] = {}
        # $defs being resolved right now; meeting one again means it is recursive.
        self._in_progress: Set[str] = set()
        # Recursive $defs name -> placeholder name used in its forward references.
        self._forward_refs: Dict[str, str] = {}

    # ---- public API ----

    def create_model_from_json_schema(
        self,
        schema: dict[str, Any],
        model_name: str = "DynamicModel",
    ) -> type[BaseModel]:
        """
        Create a Pydantic model from a JSON Schema dictionary.

        Args:
            schema: A JSON Schema dictionary containing properties and required fields.
            model_name: The name of the model.

        Returns:
            A Pydantic model class.

        """
        # Each call converts a self-contained schema; start from an empty cache so
        # a $defs type from one schema cannot leak into a later one of the same name.
        self.properties_cache = {}
        self._in_progress = set()
        self._forward_refs = {}
        defs = schema.get("$defs", {})

        # Process all type definitions
        for cls_name, cls_schema in defs.items():
            if self._get_alias_resolver(cls_schema):
                continue
            self.properties_cache[cls_name] = self._create_model(
                cls_schema,
                cls_name,
                defs,
            )

        # Built outside the cache: model_name may also be the name of a $defs entry.
        model = create_model(model_name, **self._extract_fields(schema, defs))
        if self._forward_refs:
            namespace = {
                placeholder: self.properties_cache[name]
                for name, placeholder in self._forward_refs.items()
            }
            for cached_model in self.properties_cache.values():
                cached_model.model_rebuild(_types_namespace=namespace)
        return model

    def remove_model_fields(
        self,
        model: type[BaseModel],
        fields_to_remove: Set[str],
        model_name: str,
    ) -> type[BaseModel]:
        """
        Return a copy of ``model`` with ``fields_to_remove`` dropped.

        Surviving fields keep their full ``FieldInfo`` — rebuilding from only
        (annotation, default) would erase descriptions and other metadata.
        """
        fields: Dict[str, Any] = {
            name: (field.annotation, field)
            for name, field in model.model_fields.items()
            if name not in fields_to_remove
        }
        return create_model(model_name, **fields)

    # ---- model construction ----

    def _create_model(
        self,
        schema: dict,
        model_name: str,
        defs: dict = {},
    ) -> type[BaseModel]:
        """Create a Pydantic model from a schema."""
        if model_name in self.properties_cache:
            return self.properties_cache[model_name]

        self._in_progress.add(model_name)
        fields = self._extract_fields(schema, defs)
        self._in_progress.discard(model_name)
        model = create_model(model_name, **fields)
        self.properties_cache[model_name] = model
        return model

    def _extract_fields(self, schema: dict, defs: dict) -> dict:
        """Extract Pydantic fields from schema."""
        properties = schema.get("properties", {})
        required_fields = set(schema.get("required", []))

        fields = {}
        for field_name, field_schema in properties.items():
            field_type = self._resolve_field_type(field_schema, defs)
            default_value, final_type = self._set_field_default(
                field_name,
                required_fields,
                field_type,
                field_schema,
            )

            fields[field_name] = (
                final_type,
                Field(default_value, description=field_schema.get("description", "")),
            )

        return fields

    @staticmethod
    def _set_field_default(
        field: str,
        required_fields: set[str],
        ftype: Any,
        field_schema: dict,
    ) -> tuple[Any, Any]:
        """Set default value and make type optional if needed."""
        if field in required_fields:
            return ..., ftype
        default_value = field_schema.get("default")
        if default_value is None:
            ftype = ftype | type(None)
        return default_value, ftype

    # ---- type resolution ----

    def _resolve_field_type(self, field_schema: dict, defs: dict) -> Any:
        """Resolve the Python type from a field schema."""
        if "$ref" in field_schema:
            return self._resolve_reference(field_schema, defs)
        if "enum" in field_schema:
            return self._create_literal_type(field_schema, defs)
        if "anyOf" in field_schema:
            return self._resolve_union_type(field_schema, defs)
        return self._resolve_basic_type(field_schema, defs)

    def _resolve_reference(self, field_schema: dict, defs: dict) -> Any:
        """Resolve a $ref reference."""
        ref_name = self._extract_ref_name(field_schema["$ref"])

        if ref_name not in defs:
            return self.properties_cache.get(ref_name)

        ref_schema = defs[ref_name]
        resolve_alias = self._get_alias_resolver(ref_schema)

        if ref_name in self._in_progress:
            if resolve_alias:
                # A recursive alias has no model to point a forward reference at.
                return Any
            # $defs names may not be valid identifiers, so use a placeholder.
            placeholder = self._forward_refs.setdefault(
                ref_name, f"RecursiveRef{len(self._forward_refs)}"
            )
            return ForwardRef(placeholder)

        if resolve_alias:
            self._in_progress.add(ref_name)
            alias_type = resolve_alias(ref_schema, defs)
            self._in_progress.discard(ref_name)
            return alias_type
        return self.properties_cache.get(ref_name) or self._create_model(
            ref_schema,
            ref_name,
            defs,
        )

    def _get_alias_resolver(self, schema: dict) -> Optional[Callable[..., Any]]:
        """Return the resolver for a $defs entry that is a type alias, not a model."""
        if "enum" in schema:
            return self._create_literal_type
        if "anyOf" in schema:
            return self._resolve_union_type
        if self._is_simple_array(schema):
            return self._create_list_type
        if self._is_simple_object(schema):
            return self._create_dict_type
        return None

    def _resolve_union_type(self, schema: dict, defs: dict) -> Any:
        """Resolve a Union type (anyOf)."""
        union_types = [
            self._resolve_union_option(option, defs) for option in schema["anyOf"]
        ]
        return Union[tuple(union_types)] if len(union_types) > 1 else union_types[0]

    def _resolve_union_option(self, option: dict, defs: dict) -> Any:
        """Resolve a single option in a union type."""
        if "$ref" in option:
            return self._resolve_reference(option, defs)
        if "enum" in option:
            return self._create_literal_type(option, defs)
        if option.get("type") == "null":
            return type(None)
        return self._resolve_basic_type(option, defs)

    def _resolve_basic_type(self, schema: dict, defs: dict) -> Any:
        """Resolve a basic JSON Schema type."""
        json_type = schema.get("type", "string")
        json_type = json_type[0] if isinstance(json_type, list) else json_type

        if self._is_simple_array(schema):
            return self._create_list_type(schema, defs)
        if self._is_simple_object(schema):
            return self._create_dict_type(schema, defs)
        return json_type_mapping.get(json_type, str)

    def _create_literal_type(self, schema: dict, defs: dict) -> Any:
        """Create a Literal type from an enum schema."""
        return Literal[tuple(schema["enum"])]

    def _create_list_type(self, schema: dict, defs: dict) -> Any:
        """Create a List type from schema."""
        item_type = self._resolve_field_type(schema["items"], defs)
        return List[item_type]  # type: ignore[valid-type]

    def _create_dict_type(self, schema: dict, defs: dict) -> Any:
        """Create a Dict type from schema."""
        additional_props = schema.get("additionalProperties")

        if additional_props is False or additional_props is None:
            return Dict[str, Any]

        if isinstance(additional_props, dict):
            value_type = self._resolve_field_type(additional_props, defs)
            return Dict[str, value_type]  # type: ignore[valid-type]

        return Dict[str, Any]

    def _is_simple_array(self, schema: dict) -> bool:
        """Check if schema is a simple array type."""
        return schema.get("type") == "array" and "items" in schema

    def _is_simple_object(self, schema: dict) -> bool:
        """Check if schema is a simple object type."""
        additional_props = schema.get("additionalProperties")
        return (
            schema.get("type") == "object"
            and "additionalProperties" in schema
            and additional_props is not False
            and isinstance(additional_props, dict)
        )

    @staticmethod
    def _extract_ref_name(ref_path: str) -> str:
        """Extract reference name from $ref path."""
        return ref_path.split("#/$defs/")[-1]

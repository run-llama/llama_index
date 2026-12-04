"""OpenAPI Tool."""

from dataclasses import dataclass
import json
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import om
from llama_index.core.tools import FunctionTool, ToolMetadata
from llama_index.core.tools.tool_spec.base import BaseToolSpec


@dataclass
class _JSONSchemaToolMetadata(ToolMetadata):
    parameters_schema: Optional[Dict[str, object]] = None

    def get_parameters_dict(self) -> Dict[str, object]:
        return self.parameters_schema or {"type": "object"}


class OpenAPIToolSpec(BaseToolSpec):
    """OpenAPI Tool."""

    spec_functions: List[str] = []

    def __init__(
        self,
        spec: Optional[Union[Mapping[str, object], bytes, str]] = None,
        url: Optional[str] = None,
        operation_id_filter: Optional[Callable[[str], bool]] = None,
        *,
        location: Optional[str] = None,
        inputs: Optional[Mapping[str, str]] = None,
        transport: Optional[om.Transport] = None,
        async_transport: Optional[om.AsyncTransport] = None,
    ) -> None:
        if url is not None and spec is None:
            raw: Union[bytes, str]
            raw, location = om.discover.get(url, transport=transport)
        elif spec is not None and url is None:
            raw = json.dumps(spec) if isinstance(spec, Mapping) else spec
        else:
            raise ValueError("Provide exactly one of spec or url")

        self._doc = om.compile_openapi(raw, location=location).document
        self._operation_id_filter = operation_id_filter
        self._inputs = inputs
        self._transport = transport
        self._async_transport = async_transport

    def to_tool_list(
        self,
        spec_functions: Optional[Sequence[Union[str, Tuple[str, str]]]] = None,
        func_to_metadata_mapping: Optional[Mapping[str, ToolMetadata]] = None,
    ) -> List[FunctionTool]:
        allowed = set(spec_functions) if spec_functions is not None else None
        overrides = func_to_metadata_mapping or {}
        tools: List[FunctionTool] = []
        for raw in self._doc.iter_tools():
            name = str(raw["name"])
            if (allowed is not None and name not in allowed) or (
                self._operation_id_filter and not self._operation_id_filter(name)
            ):
                continue
            tools.append(self._make_tool(name, raw, overrides.get(name)))
        return tools

    def _make_tool(
        self,
        name: str,
        raw: Mapping[str, object],
        metadata: Optional[ToolMetadata],
    ) -> FunctionTool:
        def call_sync(**kwargs: object) -> Dict[str, object]:
            return self._doc.call_tool(
                name, kwargs, inputs=self._inputs, transport=self._transport
            )

        async def call_async(**kwargs: object) -> Dict[str, object]:
            return await self._doc.call_tool_async(
                name, kwargs, inputs=self._inputs, transport=self._async_transport
            )

        desc = raw.get("description")
        schema = raw.get("inputSchema")
        return FunctionTool(
            fn=call_sync,
            async_fn=call_async,
            metadata=metadata
            or _JSONSchemaToolMetadata(
                name=name,
                description=(desc if isinstance(desc, str) and desc else name)[:1024],
                parameters_schema=schema if isinstance(schema, dict) else None,
            ),
        )

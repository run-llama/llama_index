import asyncio
import json
from pathlib import Path

import om
from llama_index.core.tools.tool_spec.base import BaseToolSpec
from llama_index.tools.openapi import OpenAPIToolSpec

PETSTORE_URL = "https://petstore3.swagger.io/openapi.json"


def test_class():
    names_of_base_classes = [b.__name__ for b in OpenAPIToolSpec.__mro__]
    assert BaseToolSpec.__name__ in names_of_base_classes


def test_opid_filter():
    openapi_spec = load_example_spec()
    llamaindex_tool_spec = OpenAPIToolSpec(
        spec=openapi_spec,
        location=PETSTORE_URL,
        operation_id_filter=lambda it: it != "getInventory",
    )
    tool_names = {t.metadata.name for t in llamaindex_tool_spec.to_tool_list()}
    assert tool_names and "getInventory" not in tool_names


def test_request_body():
    openapi_spec = load_example_spec()
    llamaindex_tool_spec = OpenAPIToolSpec(spec=openapi_spec, location=PETSTORE_URL)
    tools = {t.metadata.name: t for t in llamaindex_tool_spec.to_tool_list()}
    params = tools["placeOrder"].metadata.to_openai_tool()["function"]["parameters"]
    assert isinstance(params["properties"]["body"], dict)


def test_call_tool():
    seen = []

    def transport(req: om.HttpRequest) -> om.HttpResponse:
        seen.append((req.method, req.url))
        return om.HttpResponse(
            200, {"Content-Type": ["application/json"]}, b'{"id":1,"status":"placed"}'
        )

    async def async_transport(req: om.HttpRequest) -> om.HttpResponse:
        return transport(req)

    tools = {
        t.metadata.name: t
        for t in OpenAPIToolSpec(
            spec=load_example_spec(),
            location=PETSTORE_URL,
            transport=transport,
            async_transport=async_transport,
        ).to_tool_list()
    }
    assert "placed" in tools["getOrderById"].call(orderId=1).content
    assert "placed" in asyncio.run(tools["getOrderById"].acall(orderId=1)).content
    assert seen == [("GET", "https://petstore3.swagger.io/api/v3/store/order/1")] * 2


def load_example_spec():
    current_file_path = Path(__file__).resolve()
    example_file = current_file_path.parent / "example.json"
    with example_file.open("r", encoding="utf-8") as file:
        return json.load(file)

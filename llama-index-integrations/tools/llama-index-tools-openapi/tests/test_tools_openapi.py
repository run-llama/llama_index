import json
from pathlib import Path
import yaml

from llama_index.core.tools.tool_spec.base import BaseToolSpec
from llama_index.tools.openapi import OpenAPIToolSpec


def test_class():
    names_of_base_classes = [b.__name__ for b in OpenAPIToolSpec.__mro__]
    assert BaseToolSpec.__name__ in names_of_base_classes


def test_opid_filter():
    openapi_spec = load_example_spec()
    llamaindex_tool_spec = OpenAPIToolSpec(
        spec=openapi_spec, operation_id_filter=lambda it: it != "findPetsByTags"
    )
    spec_array = llamaindex_tool_spec.load_openapi_spec()
    deserialized = json.loads(spec_array[0].text)
    endpoints: list = deserialized["endpoints"]
    operation = next(
        filter(lambda it: it["path_template"] == "/pet/findByTags", endpoints), None
    )
    assert operation is None


def test_request_body():
    openapi_spec = load_example_spec()
    llamaindex_tool_spec = OpenAPIToolSpec(spec=openapi_spec)
    spec_array = llamaindex_tool_spec.load_openapi_spec()
    deserialized = json.loads(spec_array[0].text)
    endpoints: list = deserialized["endpoints"]
    operation = next(
        filter(
            lambda it: it["path_template"] == "/pet" and it["verb"] == "PUT", endpoints
        )
    )
    assert isinstance(operation["requestBody"], dict)


def load_example_spec():
    current_file_path = Path(__file__).resolve()
    example_file = current_file_path.parent / "example.json"
    with example_file.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def _endpoints(spec: dict) -> list:
    return json.loads(OpenAPIToolSpec(spec=spec).load_openapi_spec()[0].text)[
        "endpoints"
    ]


def test_path_level_fields_and_parameters():
    pet_id = {"name": "petId", "in": "path", "required": True}
    verbose = {"name": "verbose", "in": "query"}
    spec = {
        "openapi": "3.0.0",
        "info": {"title": "Pets", "version": "1"},
        "servers": [{"url": "https://api.example.com"}],
        "paths": {
            "/pets/{petId}": {
                "summary": "A single pet",
                "parameters": [pet_id, verbose],
                "get": {
                    "operationId": "getPet",
                    "responses": {"200": {"description": "ok"}},
                },
                "delete": {
                    "operationId": "deletePet",
                    "parameters": [{**verbose, "description": "override"}],
                    "responses": {"200": {"description": "ok"}},
                },
            }
        },
    }

    endpoints = {endpoint["verb"]: endpoint for endpoint in _endpoints(spec)}

    assert set(endpoints) == {"GET", "DELETE"}
    assert endpoints["GET"]["parameters"] == [pet_id, verbose]
    assert endpoints["DELETE"]["parameters"] == [
        pet_id,
        {**verbose, "description": "override"},
    ]


def test_spec_without_servers():
    spec = {
        "openapi": "3.0.0",
        "info": {"title": "Pets", "version": "1"},
        "paths": {
            "/pets": {
                "get": {"operationId": "listPets", "responses": {"200": {}}},
            }
        },
    }

    parsed = json.loads(OpenAPIToolSpec(spec=spec).load_openapi_spec()[0].text)

    assert parsed["servers"] == []
    assert [endpoint["path_template"] for endpoint in parsed["endpoints"]] == ["/pets"]

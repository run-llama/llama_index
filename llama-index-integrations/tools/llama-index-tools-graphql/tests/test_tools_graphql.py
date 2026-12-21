from unittest.mock import patch

import pytest
from llama_index.core.tools.tool_spec.base import BaseToolSpec
from llama_index.tools.graphql import GraphQLToolSpec


def test_class():
    names_of_base_classes = [b.__name__ for b in GraphQLToolSpec.__mro__]
    assert BaseToolSpec.__name__ in names_of_base_classes


@pytest.mark.parametrize(
    ("variables", "expected"),
    [('{"id": "1"}', {"id": "1"}), ("", {}), ({"id": "1"}, {"id": "1"})],
)
def test_variables_are_sent_as_an_object(variables, expected):
    with patch("requests.post") as mock_post:
        mock_post.return_value.text = "{}"
        GraphQLToolSpec(url="https://example.com/graphql").graphql_request(
            query="query Ship($id: ID!) { ship(id: $id) { name } }",
            variables=variables,
            operation_name="Ship",
        )

    assert mock_post.call_args.kwargs["json"]["variables"] == expected

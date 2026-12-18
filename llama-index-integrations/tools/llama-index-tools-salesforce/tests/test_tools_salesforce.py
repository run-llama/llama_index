from unittest.mock import MagicMock, patch

import pytest
from simple_salesforce import SalesforceError

from llama_index.core.tools.tool_spec.base import BaseToolSpec
from llama_index.tools.salesforce import SalesforceToolSpec


def test_class():
    names_of_base_classes = [b.__name__ for b in SalesforceToolSpec.__mro__]
    assert BaseToolSpec.__name__ in names_of_base_classes


@pytest.fixture
def tool():
    with patch("simple_salesforce.Salesforce") as sf_cls:
        sf_cls.return_value = MagicMock()
        yield SalesforceToolSpec(username="u", password="p", security_token="t")


def salesforce_error():
    return SalesforceError("https://example.my.salesforce.com", 400, "Account", "bad")


def test_tool_list_includes_describe_object(tool):
    names = [t.metadata.name for t in tool.to_tool_list()]
    assert names == ["execute_sosl", "execute_soql", "describe_object"]


def test_execute_soql_returns_payload(tool):
    tool.sf.query_all.return_value = {"totalSize": 1, "records": [{"Id": "001"}]}
    assert tool.execute_soql("SELECT Id FROM Account")["totalSize"] == 1
    tool.sf.query_all.assert_called_once_with("SELECT Id FROM Account")


def test_execute_soql_returns_error_text(tool):
    tool.sf.query_all.side_effect = salesforce_error()
    assert tool.execute_soql("SELECT Nope FROM Account").startswith(
        "Error running SOQL query"
    )


def test_execute_sosl_returns_error_text(tool):
    tool.sf.search.side_effect = salesforce_error()
    assert tool.execute_sosl("FIND {x}").startswith("Error running SOSL query")


def test_describe_object_returns_compact_fields(tool):
    tool.sf.Opportunity.describe.return_value = {
        "name": "Opportunity",
        "fields": [
            {"name": "Name", "label": "Name", "type": "string", "referenceTo": []},
            {
                "name": "StageName",
                "label": "Stage",
                "type": "picklist",
                "referenceTo": [],
                "picklistValues": [
                    {"value": "Prospecting", "active": True},
                    {"value": "Old Stage", "active": False},
                ],
            },
            {
                "name": "AccountId",
                "label": "Account ID",
                "type": "reference",
                "referenceTo": ["Account"],
                "picklistValues": [],
            },
        ],
    }
    assert tool.describe_object("Opportunity") == [
        {"name": "Name", "label": "Name", "type": "string"},
        {
            "name": "StageName",
            "label": "Stage",
            "type": "picklist",
            "picklistValues": ["Prospecting"],
        },
        {
            "name": "AccountId",
            "label": "Account ID",
            "type": "reference",
            "referenceTo": ["Account"],
        },
    ]


def test_describe_object_returns_error_text(tool):
    tool.sf.Nope__c.describe.side_effect = salesforce_error()
    assert tool.describe_object("Nope__c").startswith("Error describing Nope__c")

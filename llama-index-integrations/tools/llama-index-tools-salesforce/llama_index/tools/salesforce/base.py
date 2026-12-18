from typing import Any, Dict, List, Union

from llama_index.core.tools.tool_spec.base import BaseToolSpec


class SalesforceToolSpec(BaseToolSpec):
    """
    Salesforce tool spec.

    Gives the agent the ability to interact with Salesforce using simple_salesforce

    """

    spec_functions = ["execute_sosl", "execute_soql", "describe_object"]

    def __init__(self, **kargs) -> None:
        """Initialize with parameters for Salesforce connection."""
        from simple_salesforce import Salesforce

        self.sf = Salesforce(**kargs)

    def execute_sosl(self, search: str) -> str:
        """
        Returns the result of a Salesforce search as a dict decoded from
        the Salesforce response JSON payload.

        Arguments:
        * search -- the fully formatted SOSL search string, e.g.
                    `FIND {Waldo}`.

        """
        from simple_salesforce import SalesforceError

        try:
            res = self.sf.search(search)
        except SalesforceError as err:
            return f"Error running SOSL query: {err}"
        return res

    def execute_soql(self, query: str) -> str:
        """
        Returns the full set of results for the `query`. This is a
        convenience wrapper around `query(...)` and `query_more(...)`.
        The returned dict is the decoded JSON payload from the final call to
        Salesforce, but with the `totalSize` field representing the full
        number of results retrieved and the `records` list representing the
        full list of records retrieved.

        Arguments:
        * query -- the SOQL query to send to Salesforce, e.g.
                   SELECT Id FROM Lead WHERE Email = "waldo@somewhere.com".

        """
        from simple_salesforce import SalesforceError

        try:
            res = self.sf.query_all(query)
        except SalesforceError as err:
            return f"Error running SOQL query: {err}"
        return res

    def describe_object(self, object_name: str) -> Union[str, List[Dict[str, Any]]]:
        """
        Returns the fields of a Salesforce object, so that valid SOQL and SOSL
        can be written without guessing field names.

        Each field is a dict with its API `name`, `label` and `type`. Picklist
        fields also list their active `picklistValues`, and lookup fields list
        the objects they point to in `referenceTo`.

        Arguments:
        * object_name -- the API name of the object, e.g. `Account`,
                         `Opportunity` or `Invoice__c`.

        """
        from simple_salesforce import SalesforceError

        try:
            res = getattr(self.sf, object_name).describe()
        except SalesforceError as err:
            return f"Error describing {object_name}: {err}"

        fields = []
        for field in res.get("fields", []):
            info = {
                "name": field["name"],
                "label": field.get("label"),
                "type": field.get("type"),
            }
            if field.get("referenceTo"):
                info["referenceTo"] = field["referenceTo"]
            picklist = [
                v["value"] for v in field.get("picklistValues") or [] if v.get("active")
            ]
            if picklist:
                info["picklistValues"] = picklist
            fields.append(info)
        return fields

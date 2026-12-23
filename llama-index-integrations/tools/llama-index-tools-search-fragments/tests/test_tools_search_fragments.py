import json
from unittest.mock import patch

from llama_index.core.tools.tool_spec.base import BaseToolSpec
from llama_index.tools.search_fragments import SearchFragmentsToolSpec


def test_class():
    names_of_base_classes = [b.__name__ for b in SearchFragmentsToolSpec.__mro__]
    assert BaseToolSpec.__name__ in names_of_base_classes


def test_spec_functions():
    for name in ["scan_document", "verify_claim", "resolve_fragment", "gate_probe"]:
        assert name in SearchFragmentsToolSpec.spec_functions


def test_to_tool_list():
    tools = SearchFragmentsToolSpec().to_tool_list()
    assert {t.metadata.name for t in tools} == {
        "scan_document",
        "verify_claim",
        "resolve_fragment",
        "gate_probe",
    }


@patch("searchfragments.SearchFragments.call")
def test_verify_claim_passes_claim_and_returns_json(mock_call):
    mock_call.return_value = {"verdict": "supported", "evidence": []}
    out = SearchFragmentsToolSpec().verify_claim("Marie Curie won two Nobel Prizes.")
    mock_call.assert_called_once_with(
        "verify_claim", {"claim": "Marie Curie won two Nobel Prizes."}
    )
    assert json.loads(out)["verdict"] == "supported"


@patch("searchfragments.SearchFragments.call")
def test_scan_document(mock_call):
    mock_call.return_value = {"elements": [{"text": "x", "verdict": "supported"}]}
    out = SearchFragmentsToolSpec().scan_document(document="x")
    assert mock_call.call_args[0][0] == "scan_document"
    assert json.loads(out)["elements"][0]["verdict"] == "supported"


@patch("searchfragments.SearchFragments.call")
def test_resolve_fragment_and_gate_probe(mock_call):
    mock_call.return_value = {"outcome": "resolved"}
    spec = SearchFragmentsToolSpec()
    spec.resolve_fragment(
        "the film where a man relives one day", my_guess="Groundhog Day"
    )
    assert mock_call.call_args[0] == (
        "resolve_fragment",
        {
            "fragment": "the film where a man relives one day",
            "my_guess": "Groundhog Day",
            "skip_gate": None,
        },
    )
    spec.gate_probe("a song about a yellow submarine")
    assert mock_call.call_args[0][0] == "gate_probe"

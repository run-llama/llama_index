from unittest.mock import MagicMock, patch

from llama_index.tools.litwit import LitWitToolSpec

HASH = "1f139f88aa65db08ea24cd67673ee611c3d8b7b9ea6e5e9c8ae73e8313983dca"


def test_verify_hash():
    mock_litwit = MagicMock()
    mock_litwit.verify.return_value = {"matches": [{"entry_id": "lw-000030"}]}
    with patch.dict("sys.modules", {"litwit": mock_litwit}):
        result = LitWitToolSpec().verify_hash(HASH)
    assert result["matches"][0]["entry_id"] == "lw-000030"


def test_attest_requires_key(monkeypatch):
    monkeypatch.delenv("LITWIT_PRIVATE_KEY", raising=False)
    try:
        LitWitToolSpec().attest_text("text", "Title")
        assert False
    except ValueError:
        pass

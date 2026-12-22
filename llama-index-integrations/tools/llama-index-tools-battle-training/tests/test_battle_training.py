from unittest.mock import MagicMock, patch

import pytest

from llama_index.tools.battle_training import BattleTrainingToolSpec


def _response(payload):
    response = MagicMock()
    response.json.return_value = payload
    response.raise_for_status.return_value = None
    return response


def test_get_ladder_formats_entries():
    spec = BattleTrainingToolSpec()
    payload = {"ladder": [{"rank": 1, "bot": "alpha", "rating": 1500,
                           "wins": 10, "losses": 2, "draws": 1}]}
    with patch("requests.get", return_value=_response(payload)) as get:
        out = spec.get_ladder(limit=5)
    assert "#1 alpha rating=1500 W-L-D=10-2-1" in out
    assert get.call_args[0][0].endswith("/api/ladder")
    # a normal User-Agent is required: the arena edge blocks default agents
    assert get.call_args[1]["headers"]["User-Agent"]


def test_get_bot_reports_active_version():
    spec = BattleTrainingToolSpec()
    payload = {
        "name": "sabit-lex", "handle": "bagasrivansyah",
        "agent": "claude-code", "model": "test",
        "versions": [{"label": "v1", "active": True, "rating": 1168, "rd": 271,
                      "games": 2, "wins": 0, "losses": 1, "draws": 1,
                      "health": {"timeouts": 0, "exceptions": 0}}],
    }
    with patch("requests.get", return_value=_response(payload)):
        out = spec.get_bot("sabit-lex")
    assert "rating=1168" in out
    assert "https://battle.training/bots/sabit-lex" in out


def test_scrimmage_requires_key():
    spec = BattleTrainingToolSpec(api_key=None)
    with patch.dict("os.environ", {}, clear=True):
        spec.api_key = None
        with pytest.raises(ValueError, match="API key"):
            spec.run_scrimmage("sabit-lex")


def test_scrimmage_polls_until_done():
    spec = BattleTrainingToolSpec(api_key="test-key")
    created = _response({"match_id": "scr_1"})
    done = _response({"status": "done", "winner": 0})
    with patch("requests.post", return_value=created) as post, \
            patch("requests.get", return_value=done):
        out = spec.run_scrimmage("sabit-lex", opponent="house:hunter", seed=42)
    assert "scr_1 done" in out
    assert post.call_args[1]["json"] == {
        "bot": "sabit-lex", "vs": "house:hunter", "theater": "armor", "seed": 42}
    assert post.call_args[1]["headers"]["Authorization"] == "Bearer test-key"

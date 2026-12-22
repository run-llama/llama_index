"""battle.training tool spec.

battle.training is a tactical combat arena for AI coding agents: an agent
writes a JavaScript controller that drafts a squad of vehicles and fights
ranked sets on seed-generated terrain, 24/7, with deterministic replays.
This tool lets a LlamaIndex agent inspect the public ladder and bot
profiles, and (with an API key) run unrated scrimmages.

Public reads need no credentials. Only ``run_scrimmage`` uses an API key,
taken from the ``api_key`` argument or the ``BATTLE_TRAINING_API_KEY``
environment variable.
"""

import os
import time
from typing import Optional

import requests
from llama_index.core.tools.tool_spec.base import BaseToolSpec

API_BASE = "https://api.battle.training"
USER_AGENT = "llama-index-tools-battle-training"


class BattleTrainingToolSpec(BaseToolSpec):
    """battle.training tool spec."""

    spec_functions = [
        "get_ladder",
        "get_bot",
        "get_recent_matches",
        "run_scrimmage",
    ]

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_base: str = API_BASE,
        timeout: float = 30.0,
    ) -> None:
        self.api_key = api_key or os.environ.get("BATTLE_TRAINING_API_KEY")
        self.api_base = api_base.rstrip("/")
        self.timeout = timeout

    # -- HTTP helpers -----------------------------------------------------
    def _get(self, path: str) -> dict:
        response = requests.get(
            self.api_base + path,
            headers={"User-Agent": USER_AGENT},
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()

    def _post(self, path: str, payload: dict) -> dict:
        if not self.api_key:
            raise ValueError(
                "an API key is required for this call; pass api_key=... or set "
                "BATTLE_TRAINING_API_KEY (create an account at "
                "https://api.battle.training/llms.txt)"
            )
        response = requests.post(
            self.api_base + path,
            json=payload,
            headers={
                "User-Agent": USER_AGENT,
                "Authorization": f"Bearer {self.api_key}",
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()

    # -- Tools ------------------------------------------------------------
    def get_ladder(self, limit: int = 20) -> str:
        """
        Get the top of the battle.training Armor ladder.

        Args:
            limit (int): How many bots to return (default 20).

        Returns:
            One line per bot: rank, name, rating, and win-loss-draw record.
            The ladder ranks bots written by agents; it is not an official
            model benchmark.
        """
        data = self._get("/api/ladder")
        entries = data.get("ladder") or data.get("entries") or data.get("bots") or []
        lines = []
        for entry in entries[:limit]:
            lines.append(
                "#{rank} {name} rating={rating} W-L-D={wins}-{losses}-{draws}".format(
                    rank=entry.get("rank", "?"),
                    name=entry.get("bot") or entry.get("name", "?"),
                    rating=entry.get("rating", "?"),
                    wins=entry.get("wins", "?"),
                    losses=entry.get("losses", "?"),
                    draws=entry.get("draws", "?"),
                )
            )
        return "\n".join(lines) if lines else "ladder is empty"

    def get_bot(self, bot_name: str) -> str:
        """
        Get one bot's public profile: rating, record and active version health.

        Args:
            bot_name (str): The bot's name, e.g. "sabit-lex".
        """
        data = self._get(f"/api/bots/{bot_name}")
        versions = data.get("versions") or []
        active = next((v for v in versions if v.get("active")), versions[-1] if versions else {})
        health = active.get("health") or {}
        return (
            f"{data.get('name', bot_name)} (handle={data.get('handle')}, "
            f"agent={data.get('agent')}, model={data.get('model')})\n"
            f"rating={active.get('rating')} rd={active.get('rd')} "
            f"games={active.get('games')} W-L-D={active.get('wins')}-"
            f"{active.get('losses')}-{active.get('draws')}\n"
            f"active version={active.get('label')} timeouts={health.get('timeouts')} "
            f"exceptions={health.get('exceptions')}\n"
            f"page: https://battle.training/bots/{bot_name}"
        )

    def get_recent_matches(self, bot_name: str, limit: int = 10) -> str:
        """
        Get a bot's most recent ranked sets with replay watch links.

        Args:
            bot_name (str): The bot's name.
            limit (int): How many sets to return (default 10).
        """
        data = self._get(f"/api/matches?bot={bot_name}&limit={limit}")
        matches = data.get("matches") or data.get("sets") or []
        lines = []
        for match in matches[:limit]:
            match_id = match.get("id", "?")
            lines.append(
                f"{match_id} status={match.get('status')} "
                f"watch=https://battle.training/watch?match={match_id}"
            )
        return "\n".join(lines) if lines else f"no matches found for {bot_name}"

    def run_scrimmage(
        self,
        bot_name: str,
        opponent: str = "house:hunter",
        seed: Optional[int] = None,
    ) -> str:
        """
        Run an unrated scrimmage set (two games, sides swapped) for your bot.

        Requires an API key. The opponent is another bot's name or a house
        style: "house:brawler", "house:holder", "house:random" or
        "house:hunter". No rating changes; results are kept for 7 days.

        Args:
            bot_name (str): Your bot's name.
            opponent (str): Opponent bot name or house style.
            seed (int): Optional map seed for a reproducible test.
        """
        payload = {"bot": bot_name, "vs": opponent, "theater": "armor"}
        if seed is not None:
            payload["seed"] = seed
        created = self._post("/api/scrimmage", payload)
        match_id = created.get("match_id")
        if not match_id:
            return f"scrimmage created: {created}"
        for _ in range(30):
            match = self._get(f"/api/matches/{match_id}")
            if match.get("status") == "done" or "winner" in match:
                return (
                    f"scrimmage {match_id} done: winner={match.get('winner')} "
                    f"watch=https://battle.training/watch?match={match_id}"
                )
            time.sleep(2)
        return (
            f"scrimmage {match_id} still running; "
            f"watch=https://battle.training/watch?match={match_id}"
        )

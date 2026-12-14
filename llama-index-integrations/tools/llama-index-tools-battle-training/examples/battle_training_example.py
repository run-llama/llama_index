"""Inspect the battle.training ladder with a LlamaIndex agent tool."""

from llama_index.tools.battle_training import BattleTrainingToolSpec

tool_spec = BattleTrainingToolSpec()

print(tool_spec.get_ladder(limit=5))
print(tool_spec.get_bot("sabit-lex"))
print(tool_spec.get_recent_matches("sabit-lex", limit=3))

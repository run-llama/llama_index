---
title: Evaluate LlamaIndex SQL Agents With MindzEval
---

[MindzEval](https://github.com/MindzKonnected/mindzeval) is an open-source evaluation framework for text-to-SQL agents. It grades SQL agents by comparing **execution results** against reference queries, validating answer keys first, scoring agent **behavior** (`answer`, `clarify`, `decline`), checking SQL safety constraints (read-only enforcement, forbidden tables, PII), and optionally running AI-as-a-Judge rubrics.

MindzEval includes a built-in zero-dependency `llamaindex_adapter` that works with both `NLSQLTableQueryEngine` (reading `str(response)` and `response.metadata["sql_query"]`) and event-driven LlamaIndex `Workflow` SQL agents.

## Installation

```bash
pip install mindzeval llama-index-core llama-index-llms-openai sqlalchemy
```

Set your LLM provider key (for example `OPENAI_API_KEY`):

```bash
export OPENAI_API_KEY="your-key"
```

## Evaluating `NLSQLTableQueryEngine`

Save your agent entrypoint as `agent.py`:

```python
import sqlite3
from pathlib import Path

from llama_index.core import SQLDatabase
from llama_index.core.query_engine import NLSQLTableQueryEngine
from llama_index.llms.openai import OpenAI
from sqlalchemy import create_engine

from mindzeval import llamaindex_adapter

DB_PATH = Path(__file__).parent / "films.db"


def ensure_db() -> None:
    if DB_PATH.exists():
        return
    db = sqlite3.connect(DB_PATH)
    db.execute(
        "CREATE TABLE films (id INTEGER PRIMARY KEY, title TEXT, genre TEXT, country TEXT)"
    )
    db.executemany(
        "INSERT INTO films VALUES (?, ?, ?, ?)",
        [
            (1, "Solaris Two", "Sci-Fi", "Spain"),
            (2, "Madrid Midnight", "Drama", "Spain"),
            (3, "Orbit Zero", "Sci-Fi", "Spain"),
            (4, "Tokyo Echo", "Sci-Fi", "Japan"),
        ],
    )
    db.commit()
    db.close()


ensure_db()
engine = create_engine(f"sqlite:///file:{DB_PATH}?mode=ro&uri=true")
sql_database = SQLDatabase(engine, include_tables=["films"])
llm = OpenAI(model="gpt-4o-mini", temperature=0)
query_engine = NLSQLTableQueryEngine(sql_database=sql_database, llm=llm)

# Built-in helper: extracts answer text and response.metadata["sql_query"]
answer = llamaindex_adapter(query_engine)
```

For event-driven LlamaIndex `Workflow` agents, pass the workflow instance directly (with `start_event_factory=...` if using a custom `StartEvent` subclass):

```python
answer = llamaindex_adapter(
    workflow,
    start_event_factory=lambda q, h, p: AskEvent(messages=..., model=p.get("model")),
)
```

## Configure and Run Evaluation

Create `mindzeval.yaml`:

```yaml
project: llamaindex-films

agent:
  type: python
  target: agent:answer

database:
  url: sqlite:///films.db

datasets:
  - dataset.yaml

output:
  dir: mindzeval-results
  formats: [csv, json, html]
```

Create `dataset.yaml`:

```yaml
defaults:
  key: id

cases:
  - id: scifi_from_spain
    question: Which sci-fi films are from Spain?
    reference_sql: SELECT id FROM films WHERE genre = 'Sci-Fi' AND country = 'Spain'

  - id: total_films
    question: How many films are in the database?
    compare: scalar
    reference_sql: SELECT COUNT(*) FROM films
```

Validate your reference queries against the database and run the evaluation:

```bash
mindzeval validate
mindzeval run
```

## Resources

- [MindzEval Repository](https://github.com/MindzKonnected/mindzeval)
- [MindzEval LlamaIndex Integration Guide](https://github.com/MindzKonnected/mindzeval/blob/main/docs/integrations/llamaindex.md)
- [Full Runnable LlamaIndex Workflow Example (multi-turn, behavior, and AI judge)](https://github.com/MindzKonnected/mindzeval-integration-examples/tree/main/llamaindex)

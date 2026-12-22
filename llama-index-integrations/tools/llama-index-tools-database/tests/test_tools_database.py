import pytest
from llama_index.core.tools.tool_spec.base import BaseToolSpec
from llama_index.core.utilities.sql_wrapper import SQLDatabase
from llama_index.tools.database import DatabaseToolSpec
from sqlalchemy import create_engine, make_url, text
from sqlalchemy.exc import NoSuchTableError


def test_class():
    names_of_base_classes = [b.__name__ for b in DatabaseToolSpec.__mro__]
    assert BaseToolSpec.__name__ in names_of_base_classes


def _engine_with_two_tables(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE allowed (x INTEGER)"))
        connection.execute(text("CREATE TABLE hidden (y INTEGER)"))
    return engine


def test_respects_sql_database_include_tables(tmp_path):
    engine = _engine_with_two_tables(tmp_path)
    tool = DatabaseToolSpec(
        sql_database=SQLDatabase(engine, include_tables=["allowed"])
    )

    assert tool.list_tables() == ["allowed"]
    assert "hidden" not in tool.describe_tables()
    with pytest.raises(NoSuchTableError):
        tool.describe_tables(["hidden"])


def test_credentials_with_special_characters_are_escaped(tmp_path, monkeypatch):
    engine = _engine_with_two_tables(tmp_path)
    uris = []

    def fake_from_uri(uri, *args, **kwargs):
        uris.append(uri)
        return SQLDatabase(engine)

    monkeypatch.setattr(SQLDatabase, "from_uri", staticmethod(fake_from_uri))
    DatabaseToolSpec(
        scheme="postgresql",
        host="db.example.com",
        port="5432",
        user="user",
        password="p@ss/w#rd",
        dbname="app",
    )

    url = make_url(uris[0])
    assert url.host == "db.example.com"
    assert url.port == 5432
    assert url.username == "user"
    assert url.password == "p@ss/w#rd"
    assert url.database == "app"

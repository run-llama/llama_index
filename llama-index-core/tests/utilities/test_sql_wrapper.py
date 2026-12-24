from typing import Generator

import pytest
from llama_index.core.utilities.sql_wrapper import (
    SQLDatabase,
    _add_schema_prefix_to_sql,
)
from sqlalchemy import Column, Integer, MetaData, String, Table, create_engine


# Create a fixture for the database instance
@pytest.fixture()
def sql_database(request: pytest.FixtureRequest) -> Generator[SQLDatabase, None, None]:
    engine = create_engine("sqlite:///:memory:")
    metadata = MetaData()
    table_name = "test_table"
    Table(
        table_name,
        metadata,
        Column("id", Integer, primary_key=True),
        Column("name", String),
    )
    metadata.create_all(engine)

    max_string_length = getattr(
        request, "param", 300
    )  # Default value for max_string_length
    yield SQLDatabase(
        engine=engine,
        metadata=metadata,
        sample_rows_in_table_info=1,
        max_string_length=max_string_length,
    )

    metadata.drop_all(engine)


# Test initialization
def test_init(sql_database: SQLDatabase) -> None:
    assert sql_database.engine
    assert isinstance(sql_database.metadata_obj, MetaData)


# NOTE: Test is failing after removing langchain for some reason.
# # Test from_uri method
# def test_from_uri(mocker: MockerFixture) -> None:
#     mocked = mocker.patch("llama_index.core.legacy.utilities.sql_wrapper.create_engine")
#     SQLDatabase.from_uri("sqlite:///:memory:")
#     mocked.assert_called_once_with("sqlite:///:memory:", **{})


# Test get_table_columns method
def test_get_table_columns(sql_database: SQLDatabase) -> None:
    columns = sql_database.get_table_columns("test_table")
    assert [column["name"] for column in columns] == ["id", "name"]


# Test get_single_table_info method
def test_get_single_table_info(sql_database: SQLDatabase) -> None:
    assert sql_database.get_single_table_info("test_table") == (
        "Table 'test_table' has columns: id (INTEGER), name (VARCHAR), ."
    )


# Test insert and run_sql method
def test_insert_and_run_sql(sql_database: SQLDatabase) -> None:
    result_str, _ = sql_database.run_sql("SELECT * FROM test_table;")
    assert result_str == "[]"

    sql_database.insert_into_table("test_table", {"id": 1, "name": "Paul McCartney"})

    result_str, _ = sql_database.run_sql("SELECT * FROM test_table;")

    assert result_str == "[(1, 'Paul McCartney')]"


# Test query results truncation
@pytest.mark.parametrize("sql_database", [7], indirect=True)
def test_run_sql_truncation(sql_database: SQLDatabase) -> None:
    result_str, _ = sql_database.run_sql("SELECT * FROM test_table;")
    assert result_str == "[]"

    sql_database.insert_into_table("test_table", {"id": 1, "name": "Paul McCartney"})

    result_str, _ = sql_database.run_sql("SELECT * FROM test_table;")

    assert result_str == "[(1, 'Paul...')]"


# Test if long strings are not being truncated with large max_string_length
@pytest.mark.parametrize("sql_database", [10000], indirect=True)
def test_long_string_no_truncation(sql_database: SQLDatabase) -> None:
    result_str, _ = sql_database.run_sql("SELECT * FROM test_table;")
    assert result_str == "[]"

    long_string = "a" * (500)
    sql_database.insert_into_table("test_table", {"id": 1, "name": long_string})

    result_str, _ = sql_database.run_sql("SELECT * FROM test_table;")

    assert result_str == f"[(1, '{long_string}')]"


# --- Tests for _add_schema_prefix (CTE support) ---


def test_schema_prefix_simple_from(sql_database: SQLDatabase) -> None:
    sql_database._schema = "myschema"
    result = sql_database._add_schema_prefix("SELECT * FROM users")
    assert result == "SELECT * FROM myschema.users"


def test_schema_prefix_simple_join(sql_database: SQLDatabase) -> None:
    sql_database._schema = "myschema"
    result = sql_database._add_schema_prefix(
        "SELECT * FROM users JOIN orders ON users.id = orders.user_id"
    )
    assert "FROM myschema.users" in result
    assert "JOIN myschema.orders" in result


def test_schema_prefix_preserves_cte_names(sql_database: SQLDatabase) -> None:
    sql_database._schema = "myschema"
    cmd = "WITH my_cte AS (SELECT * FROM users) SELECT * FROM my_cte"
    result = sql_database._add_schema_prefix(cmd)
    assert "FROM myschema.users" in result
    assert "FROM my_cte" in result
    assert "myschema.my_cte" not in result


def test_schema_prefix_multiple_ctes(sql_database: SQLDatabase) -> None:
    sql_database._schema = "myschema"
    cmd = (
        "WITH cte1 AS (SELECT * FROM users), "
        "cte2 AS (SELECT * FROM orders) "
        "SELECT * FROM cte1 JOIN cte2 ON cte1.id = cte2.user_id"
    )
    result = sql_database._add_schema_prefix(cmd)
    assert "FROM myschema.users" in result
    assert "FROM myschema.orders" in result
    assert "FROM cte1" in result
    assert "JOIN cte2" in result
    assert "myschema.cte1" not in result
    assert "myschema.cte2" not in result


def test_schema_prefix_recursive_cte(sql_database: SQLDatabase) -> None:
    sql_database._schema = "myschema"
    cmd = (
        "WITH RECURSIVE subordinates AS ("
        "SELECT id, name FROM employees WHERE manager_id IS NULL "
        "UNION ALL "
        "SELECT e.id, e.name FROM employees e "
        "JOIN subordinates s ON e.manager_id = s.id"
        ") SELECT * FROM subordinates"
    )
    result = sql_database._add_schema_prefix(cmd)
    assert "FROM myschema.employees" in result
    assert "FROM subordinates" in result
    assert "myschema.subordinates" not in result


def test_schema_prefix_skips_already_qualified(sql_database: SQLDatabase) -> None:
    sql_database._schema = "myschema"
    result = sql_database._add_schema_prefix("SELECT * FROM other_schema.users")
    assert "FROM other_schema.users" in result
    assert "myschema.other_schema" not in result


def test_schema_prefix_left_join(sql_database: SQLDatabase) -> None:
    sql_database._schema = "myschema"
    result = sql_database._add_schema_prefix(
        "SELECT * FROM users LEFT JOIN orders ON users.id = orders.user_id"
    )
    assert "FROM myschema.users" in result
    assert "JOIN myschema.orders" in result


def test_schema_prefix_subquery_not_prefixed(sql_database: SQLDatabase) -> None:
    sql_database._schema = "myschema"
    result = sql_database._add_schema_prefix(
        "SELECT * FROM (SELECT id FROM users) AS sub"
    )
    # The subquery opener '(' should not be treated as a table name
    assert "FROM myschema.users" in result
    assert "myschema.(SELECT" not in result


def test_schema_prefix_cte_join_inside_body(sql_database: SQLDatabase) -> None:
    sql_database._schema = "myschema"
    cmd = (
        "WITH active AS (SELECT * FROM users WHERE active = 1) "
        "SELECT * FROM active JOIN orders ON active.id = orders.user_id"
    )
    result = sql_database._add_schema_prefix(cmd)
    assert "FROM myschema.users" in result
    assert "JOIN myschema.orders" in result
    assert "FROM active " in result
    assert "myschema.active" not in result


def test_schema_prefix_case_insensitive(sql_database: SQLDatabase) -> None:
    sql_database._schema = "myschema"
    result = sql_database._add_schema_prefix("select * from users join orders on 1=1")
    assert "from myschema.users" in result
    assert "join myschema.orders" in result


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        # comma-separated tables
        (
            "SELECT * FROM users u, orders o WHERE o.user_id = u.id",
            "SELECT * FROM s.users u, s.orders o WHERE o.user_id = u.id",
        ),
        # quoted table names
        ('SELECT * FROM "Users"', 'SELECT * FROM s."Users"'),
        ("SELECT * FROM `users`", "SELECT * FROM s.`users`"),
        # FROM/JOIN inside strings and comments
        (
            "SELECT 'FROM users', name FROM users",
            "SELECT 'FROM users', name FROM s.users",
        ),
        (
            "SELECT 'it''s FROM x' FROM users -- JOIN y\n/* FROM z */",
            "SELECT 'it''s FROM x' FROM s.users -- JOIN y\n/* FROM z */",
        ),
        ("SELECT $$FROM x$$ FROM users", "SELECT $$FROM x$$ FROM s.users"),
        # FROM that is part of an expression
        (
            "SELECT EXTRACT(YEAR FROM created) FROM users",
            "SELECT EXTRACT(YEAR FROM created) FROM s.users",
        ),
        (
            "SELECT TRIM(LEADING 'x' FROM name) FROM users",
            "SELECT TRIM(LEADING 'x' FROM name) FROM s.users",
        ),
        (
            "SELECT * FROM users WHERE a IS DISTINCT FROM b",
            "SELECT * FROM s.users WHERE a IS DISTINCT FROM b",
        ),
        # CTEs with column lists or MATERIALIZED
        (
            "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT * FROM n",
            "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT * FROM n",
        ),
        (
            "WITH a AS MATERIALIZED (SELECT * FROM users) SELECT * FROM a",
            "WITH a AS MATERIALIZED (SELECT * FROM s.users) SELECT * FROM a",
        ),
        # table functions and LATERAL
        (
            "SELECT * FROM users u CROSS JOIN LATERAL generate_series(1, u.id) g",
            "SELECT * FROM s.users u CROSS JOIN LATERAL generate_series(1, u.id) g",
        ),
        (
            "SELECT * FROM users u, LATERAL (SELECT * FROM orders o WHERE o.u = u.id) x",
            "SELECT * FROM s.users u, LATERAL (SELECT * FROM s.orders o WHERE o.u = u.id) x",
        ),
        # subqueries and comma lists at different levels
        (
            "SELECT * FROM (SELECT id FROM a, b) t, c WHERE x IN (1, 2)",
            "SELECT * FROM (SELECT id FROM s.a, s.b) t, s.c WHERE x IN (1, 2)",
        ),
        # a new statement ends the FROM list
        (
            "SELECT * FROM a; UPDATE b SET x = 1, y = 2",
            "SELECT * FROM s.a; UPDATE b SET x = 1, y = 2",
        ),
        # PostgreSQL E'' strings use backslash escapes
        (
            r"SELECT E'it\'s FROM users' FROM users",
            r"SELECT E'it\'s FROM users' FROM s.users",
        ),
        # commas after the FROM list are left alone
        (
            "SELECT a, b FROM users GROUP BY a, b ORDER BY a, b",
            "SELECT a, b FROM s.users GROUP BY a, b ORDER BY a, b",
        ),
        (
            "UPDATE t JOIN u ON t.id = u.id SET a = 1, b = 2",
            "UPDATE t JOIN s.u ON t.id = u.id SET a = 1, b = 2",
        ),
        (
            "INSERT INTO t SELECT * FROM u ON CONFLICT (a) DO UPDATE SET a = 1, b = 2",
            "INSERT INTO t SELECT * FROM s.u ON CONFLICT (a) DO UPDATE SET a = 1, b = 2",
        ),
        (
            "INSERT INTO t SELECT * FROM u ON DUPLICATE KEY UPDATE a = 1, b = 2",
            "INSERT INTO t SELECT * FROM s.u ON DUPLICATE KEY UPDATE a = 1, b = 2",
        ),
        # brackets are array syntax unless bracket_quotes is set
        (
            "SELECT ARRAY[(SELECT id FROM users)] FROM t",
            "SELECT ARRAY[(SELECT id FROM s.users)] FROM s.t",
        ),
    ],
)
def test_add_schema_prefix_to_sql(sql: str, expected: str) -> None:
    assert _add_schema_prefix_to_sql(sql, "s") == expected


def test_add_schema_prefix_to_sql_backslash_escapes() -> None:
    sql = r"SELECT 'it\'s FROM x' FROM users"
    expected = r"SELECT 'it\'s FROM x' FROM s.users"
    assert _add_schema_prefix_to_sql(sql, "s", backslash_escapes=True) == expected

    sql = r'SELECT "it\"s FROM x" FROM users'
    expected = r'SELECT "it\"s FROM x" FROM s.users'
    assert _add_schema_prefix_to_sql(sql, "s", backslash_escapes=True) == expected


def test_add_schema_prefix_to_sql_bracket_quotes() -> None:
    sql = "SELECT [FROM x] FROM [users]"
    expected = "SELECT [FROM x] FROM s.[users]"
    assert _add_schema_prefix_to_sql(sql, "s", bracket_quotes=True) == expected


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        (
            "SELECT 1 /* /* x */ FROM y */ FROM users",
            "SELECT 1 /* /* x */ FROM y */ FROM s.users",
        ),
        (
            "SELECT 1 /* a /* b */ it's */ FROM users",
            "SELECT 1 /* a /* b */ it's */ FROM s.users",
        ),
    ],
)
def test_add_schema_prefix_to_sql_nested_comments(sql: str, expected: str) -> None:
    assert _add_schema_prefix_to_sql(sql, "s", nested_comments=True) == expected

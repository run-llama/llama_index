"""SQL wrapper around SQLDatabase in langchain."""

import re
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from sqlalchemy import MetaData, create_engine, insert, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError, ProgrammingError

_WORD = re.compile(r"[^\W\d][\w$]*")
_NUMBER = re.compile(r"\d+(?:\.\d*)?(?:[eE][+-]?\d+)?")
_DOLLAR_QUOTE = re.compile(r"\$(?:[^\W\d]\w*)?\$")
_CLOSING_QUOTE = {'"': '"', "`": "`", "[": "]"}

# Keywords that end the list of tables in a FROM clause.
_FROM_LIST_END = frozenset(
    {
        "where",
        "group",
        "having",
        "order",
        "limit",
        "offset",
        "fetch",
        "union",
        "intersect",
        "except",
        "window",
        "qualify",
        "returning",
        "for",
        "select",
        "into",
        "set",
        "update",
    }
)
# Words after which "(" starts a subquery or a list, not a function call.
_NOT_FUNCTION_NAMES = frozenset(
    {
        "from",
        "join",
        "in",
        "exists",
        "any",
        "all",
        "some",
        "as",
        "lateral",
        "using",
        "on",
        "and",
        "or",
        "not",
        "select",
        "where",
        "union",
        "values",
        "with",
    }
)


def _tokenize_sql(
    command: str,
    backslash_escapes: bool = False,
    bracket_quotes: bool = False,
    nested_comments: bool = False,
) -> List[Tuple[str, str, int]]:
    """
    Split SQL into (kind, text, start) tokens.

    Kinds are "word", "quoted" (quoted identifier), "string", "number" and
    "punct". Whitespace and comments are skipped.
    """
    tokens: List[Tuple[str, str, int]] = []
    i, n = 0, len(command)
    while i < n:
        char = command[i]
        if char.isspace():
            i += 1
        elif command.startswith("--", i):
            end = command.find("\n", i)
            i = n if end == -1 else end
        elif command.startswith("/*", i):
            depth, j = 1, i + 2
            while depth and j < n:
                if command.startswith("*/", j):
                    depth -= 1
                    j += 2
                elif nested_comments and command.startswith("/*", j):
                    depth += 1
                    j += 2
                else:
                    j += 1
            i = j
        elif char == "'":
            # PostgreSQL E'...' strings always use backslash escapes
            escapes = backslash_escapes or (
                bool(tokens) and tokens[-1][1] in ("E", "e") and tokens[-1][2] == i - 1
            )
            j = i + 1
            while j < n:
                if escapes and command[j] == "\\":
                    j += 2
                elif command[j] == "'":
                    if not command.startswith("''", j):
                        break
                    j += 2
                else:
                    j += 1
            tokens.append(("string", command[i : j + 1], i))
            i = j + 1
        elif char in _CLOSING_QUOTE and (char != "[" or bracket_quotes):
            closing = _CLOSING_QUOTE[char]
            j = i + 1
            while j < n:
                # MySQL "..." strings use backslash escapes too
                if backslash_escapes and closing == '"' and command[j] == "\\":
                    j += 2
                    continue
                if command[j] == closing:
                    if closing != "]" and command.startswith(closing * 2, j):
                        j += 2
                        continue
                    break
                j += 1
            tokens.append(("quoted", command[i : j + 1], i))
            i = j + 1
        elif char == "$" and (dollar := _DOLLAR_QUOTE.match(command, i)):
            tag = dollar.group(0)
            end = command.find(tag, i + len(tag))
            end = n if end == -1 else end + len(tag)
            tokens.append(("string", command[i:end], i))
            i = end
        elif word := _WORD.match(command, i):
            tokens.append(("word", word.group(0), i))
            i = word.end()
        elif number := _NUMBER.match(command, i):
            tokens.append(("number", number.group(0), i))
            i = number.end()
        else:
            tokens.append(("punct", char, i))
            i += 1
    return tokens


def _skip_parens(tokens: List[Tuple[str, str, int]], start: int) -> int:
    """Return the index after the parenthesis that closes tokens[start]."""
    depth = 0
    for i in range(start, len(tokens)):
        if tokens[i][0] == "punct" and tokens[i][1] == "(":
            depth += 1
        elif tokens[i][0] == "punct" and tokens[i][1] == ")":
            depth -= 1
            if depth == 0:
                return i + 1
    return len(tokens)


def _unquote(name: str) -> str:
    if name[:1] in _CLOSING_QUOTE:
        return name[1:-1]
    return name


def _cte_names(tokens: List[Tuple[str, str, int]], words: List[str]) -> Set[str]:
    """Names defined by WITH [RECURSIVE] name [(cols)] AS [[NOT] MATERIALIZED] (...)."""
    names: Set[str] = set()
    for i, word in enumerate(words):
        if word != "with":
            continue
        j = i + 2 if i + 1 < len(words) and words[i + 1] == "recursive" else i + 1
        while j < len(tokens) and tokens[j][0] in ("word", "quoted"):
            name = _unquote(tokens[j][1]).lower()
            j += 1
            if j < len(tokens) and tokens[j][1] == "(":
                j = _skip_parens(tokens, j)
            if j >= len(words) or words[j] != "as":
                break
            j += 1
            while j < len(words) and words[j] in ("not", "materialized"):
                j += 1
            if j >= len(tokens) or tokens[j][1] != "(":
                break
            names.add(name)
            j = _skip_parens(tokens, j)
            if j >= len(tokens) or tokens[j][1] != ",":
                break
            j += 1
    return names


def _add_schema_prefix_to_sql(
    command: str,
    schema: str,
    backslash_escapes: bool = False,
    bracket_quotes: bool = False,
    nested_comments: bool = False,
) -> str:
    """
    Add ``schema.`` in front of table names in FROM and JOIN clauses.

    Table functions, subqueries, CTE names and names that are already
    qualified are left alone. Text inside strings, comments and quoted
    identifiers is never treated as SQL.
    """
    tokens = _tokenize_sql(command, backslash_escapes, bracket_quotes, nested_comments)
    words = [text.lower() if kind == "word" else "" for kind, text, _ in tokens]
    cte_names = _cte_names(tokens, words)

    inserts: List[int] = []
    function_parens: List[bool] = []  # one entry per open "(", True for calls
    from_depths: List[int] = []  # paren depths that are inside a FROM list
    expect_table = False

    for i, (kind, token, start) in enumerate(tokens):
        word = words[i]
        depth = len(function_parens)

        if kind == "punct" and token == "(":
            prev = tokens[i - 1] if i else None
            is_call = (
                prev is not None
                and prev[0] in ("word", "quoted")
                and words[i - 1] not in _NOT_FUNCTION_NAMES
                and (i + 1 >= len(words) or words[i + 1] not in ("select", "with"))
            )
            function_parens.append(is_call)
            expect_table = False
            continue

        if kind == "punct" and token == ")":
            if function_parens:
                function_parens.pop()
            from_depths = [d for d in from_depths if d <= len(function_parens)]
            expect_table = False
            continue

        if kind == "punct" and token == ";":
            from_depths = []
            expect_table = False
            continue

        if expect_table:
            expect_table = False
            if word in ("lateral", "only"):
                expect_table = True
            elif kind in ("word", "quoted"):
                end = i
                while (
                    end + 2 < len(tokens)
                    and tokens[end + 1][1] == "."
                    and tokens[end + 2][0] in ("word", "quoted")
                ):
                    end += 2
                is_function = end + 1 < len(tokens) and tokens[end + 1][1] == "("
                if (
                    end == i
                    and not is_function
                    and _unquote(token).lower() not in cte_names
                ):
                    inserts.append(start)
            continue

        in_function = bool(function_parens) and function_parens[-1]
        if word in ("from", "join") and not in_function:
            # a IS [NOT] DISTINCT FROM b
            if word == "from" and i > 0 and words[i - 1] == "distinct":
                continue
            if depth not in from_depths:
                from_depths.append(depth)
            expect_table = True
        elif depth in from_depths:
            if kind == "punct" and token == ",":
                expect_table = True
            elif word in _FROM_LIST_END:
                from_depths.remove(depth)

    parts: List[str] = []
    last = 0
    for pos in inserts:
        parts.append(command[last:pos])
        parts.append(f"{schema}.")
        last = pos
    parts.append(command[last:])
    return "".join(parts)


class SQLDatabase:
    """
    SQL Database.

    This class provides a wrapper around the SQLAlchemy engine to interact with a SQL
    database.
    It provides methods to execute SQL commands, insert data into tables, and retrieve
    information about the database schema.
    It also supports optional features such as including or excluding specific tables,
    sampling rows for table info,
    including indexes in table info, and supporting views.

    Based on langchain SQLDatabase.
    https://github.com/langchain-ai/langchain/blob/e355606b1100097665207ca259de6dc548d44c78/libs/langchain/langchain/utilities/sql_database.py#L39

    Args:
        engine (Engine): The SQLAlchemy engine instance to use for database operations.
        schema (Optional[str]): The name of the schema to use, if any.
        metadata (Optional[MetaData]): The metadata instance to use, if any.
        ignore_tables (Optional[List[str]]): List of table names to ignore. If set,
            include_tables must be None.
        include_tables (Optional[List[str]]): List of table names to include. If set,
            ignore_tables must be None.
        sample_rows_in_table_info (int): The number of sample rows to include in table
            info.
        indexes_in_table_info (bool): Whether to include indexes in table info.
        custom_table_info (Optional[dict]): Custom table info to use.
        view_support (bool): Whether to support views.
        max_string_length (int): The maximum string length to use.

    """

    def __init__(
        self,
        engine: Engine,
        schema: Optional[str] = None,
        metadata: Optional[MetaData] = None,
        ignore_tables: Optional[List[str]] = None,
        include_tables: Optional[List[str]] = None,
        sample_rows_in_table_info: int = 3,
        indexes_in_table_info: bool = False,
        custom_table_info: Optional[dict] = None,
        view_support: bool = False,
        max_string_length: int = 300,
    ):
        """Create engine from database URI."""
        self._engine = engine
        self._schema = schema
        if include_tables and ignore_tables:
            raise ValueError("Cannot specify both include_tables and ignore_tables")

        self._inspector = inspect(self._engine)

        # including view support by adding the views as well as tables to the all
        # tables list if view_support is True
        self._all_tables = set(
            self._inspector.get_table_names(schema=schema)
            + (self._inspector.get_view_names(schema=schema) if view_support else [])
        )

        self._include_tables = set(include_tables) if include_tables else set()
        if self._include_tables:
            missing_tables = self._include_tables - self._all_tables
            if missing_tables:
                raise ValueError(
                    f"include_tables {missing_tables} not found in database"
                )
        self._ignore_tables = set(ignore_tables) if ignore_tables else set()
        if self._ignore_tables:
            missing_tables = self._ignore_tables - self._all_tables
            if missing_tables:
                raise ValueError(
                    f"ignore_tables {missing_tables} not found in database"
                )
        usable_tables = self.get_usable_table_names()
        self._usable_tables = set(usable_tables) if usable_tables else self._all_tables

        if not isinstance(sample_rows_in_table_info, int):
            raise TypeError("sample_rows_in_table_info must be an integer")

        self._sample_rows_in_table_info = sample_rows_in_table_info
        self._indexes_in_table_info = indexes_in_table_info

        self._custom_table_info = custom_table_info
        if self._custom_table_info:
            if not isinstance(self._custom_table_info, dict):
                raise TypeError(
                    "table_info must be a dictionary with table names as keys and the "
                    "desired table info as values"
                )
            # only keep the tables that are also present in the database
            intersection = set(self._custom_table_info).intersection(self._all_tables)
            self._custom_table_info = {
                table: info
                for table, info in self._custom_table_info.items()
                if table in intersection
            }

        self._max_string_length = max_string_length

        self._metadata = metadata or MetaData()
        # including view support if view_support = true
        self._metadata.reflect(
            views=view_support,
            bind=self._engine,
            only=list(self._usable_tables),
            schema=self._schema,
        )

    @property
    def engine(self) -> Engine:
        """Return SQL Alchemy engine."""
        return self._engine

    @property
    def metadata_obj(self) -> MetaData:
        """Return SQL Alchemy metadata."""
        return self._metadata

    @classmethod
    def from_uri(
        cls, database_uri: str, engine_args: Optional[dict] = None, **kwargs: Any
    ) -> "SQLDatabase":
        """Construct a SQLAlchemy engine from URI."""
        _engine_args = engine_args or {}
        return cls(create_engine(database_uri, **_engine_args), **kwargs)

    @property
    def dialect(self) -> str:
        """Return string representation of dialect to use."""
        return self._engine.dialect.name

    def get_usable_table_names(self) -> Iterable[str]:
        """Get names of tables available."""
        if self._include_tables:
            return sorted(self._include_tables)
        return sorted(self._all_tables - self._ignore_tables)

    def get_table_columns(self, table_name: str) -> List[Any]:
        """Get table columns."""
        return self._inspector.get_columns(table_name)

    def get_single_table_info(self, table_name: str) -> str:
        """Get table info for a single table."""
        # same logic as table_info, but with specific table names
        template = "Table '{table_name}' has columns: {columns}, "
        try:
            # try to retrieve table comment
            table_comment = self._inspector.get_table_comment(
                table_name, schema=self._schema
            )["text"]
            if table_comment:
                template += f"with comment: ({table_comment}) "
        except NotImplementedError:
            # get_table_comment raises NotImplementedError for a dialect that does not support comments.
            pass

        template += "{foreign_keys}."
        columns = []
        for column in self._inspector.get_columns(table_name, schema=self._schema):
            if column.get("comment"):
                columns.append(
                    f"{column['name']} ({column['type']!s}): '{column.get('comment')}'"
                )
            else:
                columns.append(f"{column['name']} ({column['type']!s})")

        column_str = ", ".join(columns)
        foreign_keys = []
        for foreign_key in self._inspector.get_foreign_keys(
            table_name, schema=self._schema
        ):
            foreign_keys.append(
                f"{foreign_key['constrained_columns']} -> "
                f"{foreign_key['referred_table']}.{foreign_key['referred_columns']}"
            )
        foreign_key_str = (
            foreign_keys
            and " and foreign keys: {}".format(", ".join(foreign_keys))
            or ""
        )
        return template.format(
            table_name=table_name, columns=column_str, foreign_keys=foreign_key_str
        )

    def insert_into_table(self, table_name: str, data: dict) -> None:
        """Insert data into a table."""
        table = self._metadata.tables[table_name]
        stmt = insert(table).values(**data)
        with self._engine.begin() as connection:
            connection.execute(stmt)

    def truncate_word(self, content: Any, *, length: int, suffix: str = "...") -> str:
        """
        Truncate a string to a certain number of words, based on the max string
        length.
        """
        if not isinstance(content, str) or length <= 0:
            return content

        if len(content) <= length:
            return content

        return content[: length - len(suffix)].rsplit(" ", 1)[0] + suffix

    def _add_schema_prefix(self, command: str) -> str:
        """
        Add schema prefix to table names in FROM/JOIN clauses.

        Preserves CTE (Common Table Expression) names and already
        schema-qualified identifiers so they are not double-prefixed.
        """
        if not self._schema:
            return command
        dialect = self._engine.dialect.name
        return _add_schema_prefix_to_sql(
            command,
            self._schema,
            backslash_escapes=dialect in ("mysql", "mariadb"),
            bracket_quotes=dialect in ("mssql", "sqlite"),
            nested_comments=dialect == "postgresql",
        )

    def run_sql(self, command: str) -> Tuple[str, Dict]:
        """
        Execute a SQL statement and return a string representing the results.

        If the statement returns rows, a string of the results is returned.
        If the statement returns no rows, an empty string is returned.
        """
        with self._engine.begin() as connection:
            try:
                if self._schema:
                    command = self._add_schema_prefix(command)
                cursor = connection.execute(text(command))
            except (ProgrammingError, OperationalError) as exc:
                raise NotImplementedError(
                    f"Statement {command!r} is invalid SQL.\nError: {exc.orig}"
                ) from exc
            if cursor.returns_rows:
                result = cursor.fetchall()
                # truncate the results to the max string length
                # we can't use str(result) directly because it automatically truncates long strings
                truncated_results = []
                for row in result:
                    # truncate each column, then convert the row to a tuple
                    truncated_row = tuple(
                        self.truncate_word(column, length=self._max_string_length)
                        for column in row
                    )
                    truncated_results.append(truncated_row)
                return str(truncated_results), {
                    "result": truncated_results,
                    "col_keys": list(cursor.keys()),
                }
        return "", {}

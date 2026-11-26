"""SQL parsing, safety, transpiling and row-limiting (all via sqlglot, no model involved)."""
from __future__ import annotations

import re

import sqlglot
from sqlglot import exp
from sqlglot.errors import ErrorLevel, ParseError, SqlglotError, TokenError

DIALECTS = {"sqlite": "sqlite", "postgres": "postgres", "postgresql": "postgres", "pg": "postgres",
            "mysql": "mysql"}
SET_OP = getattr(exp, "SetOperation", exp.Union)


class SqlSyntaxError(Exception):
    pass


class UnsafeSQL(Exception):
    pass


def norm_dialect(name: str) -> str:
    try:
        return DIALECTS[name.lower()]
    except KeyError as e:
        raise ValueError(f"unsupported engine {name!r}; choose sqlite|postgres|mysql") from e


def clean_sql(sql: str) -> str:
    s = (sql or "").strip()
    s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
    s = re.sub(r"\s*```$", "", s).strip()
    while s.endswith(";"):
        s = s[:-1].rstrip()
    return s


def parse_statement(sql: str, dialect: str) -> exp.Expression:
    try:
        stmts = [s for s in sqlglot.parse(sql, read=dialect) if s is not None]
    except (ParseError, TokenError) as e:
        raise SqlSyntaxError(str(e).splitlines()[0][:300]) from e
    if not stmts:
        raise SqlSyntaxError("empty statement")
    if len(stmts) > 1:
        raise UnsafeSQL("multiple statements are not allowed")
    return stmts[0]


_FORBIDDEN = tuple(
    getattr(exp, n) for n in (
        "Insert", "Update", "Delete", "Drop", "Create", "Alter", "Command", "Merge", "Pragma", "Set",
        "Use", "Copy", "TruncateTable", "Into", "Lock", "Grant", "Revoke", "Commit", "Rollback",
        "Transaction", "Attach", "Detach", "Analyze", "Kill", "Declare",
    ) if hasattr(exp, n)
)
_BLOCKED_FUNCS = {
    "load_extension", "readfile", "writefile", "pg_sleep", "pg_read_file", "pg_read_binary_file",
    "pg_ls_dir", "lo_import", "lo_export", "dblink", "dblink_exec", "sleep", "benchmark", "load_file",
    "pg_terminate_backend", "pg_cancel_backend", "set_config", "randomblob", "zeroblob",
    "pg_advisory_lock", "get_lock",
}


def unwrap(expr: exp.Expression) -> exp.Expression:
    while isinstance(expr, exp.Subquery) and not expr.args.get("alias"):
        expr = expr.this
    return expr


def ensure_safe_select(expr: exp.Expression) -> exp.Expression:
    """Raise UnsafeSQL unless `expr` is one read-only SELECT (CTEs and set operations allowed)."""
    root = unwrap(expr)
    if not isinstance(root, (exp.Select, SET_OP)):
        raise UnsafeSQL(f"only SELECT statements are allowed (got {type(root).__name__})")
    for node in root.walk():
        n = node[0] if isinstance(node, tuple) else node
        if isinstance(n, _FORBIDDEN):
            raise UnsafeSQL(f"forbidden construct: {type(n).__name__}")
        if isinstance(n, exp.Func):
            name = n.name if isinstance(n, exp.Anonymous) else n.sql_name()
            if (name or "").lower() in _BLOCKED_FUNCS:
                raise UnsafeSQL(f"forbidden function: {name}")
    return root


def to_dialect(sql: str, read: str, write: str) -> str:
    """Transpile (e.g. SQLite -> Postgres/MySQL). Identity when dialects match."""
    if read == write:
        return sql
    try:
        return sqlglot.transpile(sql, read=read, write=write, unsupported_level=ErrorLevel.IGNORE)[0]
    except SqlglotError as e:
        raise SqlSyntaxError(f"cannot transpile {read}->{write}: {str(e).splitlines()[0][:200]}") from e


def apply_row_limit(sql: str, dialect: str, n: int | None) -> str:
    """Push LIMIT n+1 into the query when absent (so the server stops early); else leave as is."""
    if not n:
        return sql
    try:
        root = unwrap(parse_statement(sql, dialect))
    except (SqlSyntaxError, UnsafeSQL):
        return sql
    if not isinstance(root, (exp.Select, SET_OP)):
        return sql
    lim = root.args.get("limit")
    if lim is not None:
        try:
            if int(lim.expression.name) <= n + 1:
                return sql
        except (ValueError, AttributeError):
            pass
    try:
        return root.copy().limit(n + 1).sql(dialect=dialect)
    except SqlglotError:
        return sql


def cte_names(expr: exp.Expression) -> set[str]:
    return {c.alias_or_name.lower() for c in expr.find_all(exp.CTE)}


def referenced_tables(expr: exp.Expression) -> list[str]:
    ctes = cte_names(expr)
    out: list[str] = []
    for t in expr.find_all(exp.Table):
        if isinstance(t.this, exp.Identifier) and not (t.name.lower() in ctes and not t.args.get("db")):
            if t.name not in out:
                out.append(t.name)
    return out


def literal_predicates(expr: exp.Expression) -> list[tuple[exp.Column, str]]:
    """(column, literal) pairs from `col = 'x'`, `col IN ('a','b')`, `col LIKE '%x%'`."""
    out: list[tuple[exp.Column, str]] = []
    for node in expr.find_all(exp.EQ, exp.NEQ, exp.Like, exp.ILike, exp.In):
        col = node.this
        if not isinstance(col, exp.Column):
            continue
        if isinstance(node, exp.In):
            for v in node.expressions:
                if isinstance(v, exp.Literal) and v.is_string:
                    out.append((col, v.name))
        else:
            rhs = node.expression
            if isinstance(rhs, exp.Literal) and rhs.is_string:
                out.append((col, rhs.name))
    return out

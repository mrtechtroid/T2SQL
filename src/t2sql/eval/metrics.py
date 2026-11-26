"""Execution accuracy, linker recall and failure classification (all deterministic)."""
from __future__ import annotations

from sqlglot import exp

from ..db.base import DBError
from ..models import Catalog
from ..sql.dialect import SqlSyntaxError, UnsafeSQL, literal_predicates, parse_statement
from ..sql.schema_check import check_and_canonicalize

# evaluation failure taxonomy (matches the design document)
F_SYNTAX, F_UNKNOWN_ID, F_WRONG_TABLE = "syntax", "unknown_identifier", "wrong_table"
F_WRONG_JOIN, F_WRONG_VALUE, F_SEMANTIC = "wrong_join", "wrong_value", "semantic"
F_NO_OUTPUT, F_TIMEOUT = "no_output", "timeout"


def _norm(v):
    return round(v, 6) if isinstance(v, float) else (v.hex() if isinstance(v, bytes) else v)


def execution_match(pred: list[tuple], gold: list[tuple], ordered: bool = False) -> bool:
    p = [tuple(_norm(x) for x in r) for r in pred]
    g = [tuple(_norm(x) for x in r) for r in gold]
    if ordered:
        return p == g
    return set(p) == set(g)            # BIRD / OmniSQL convention: set equality of result tuples


def has_order_by(sql: str) -> bool:
    try:
        return parse_statement(sql, "sqlite").args.get("order") is not None
    except (SqlSyntaxError, UnsafeSQL):
        return False


def gold_schema_usage(gold_sql: str, catalog: Catalog) -> tuple[set[str], set[tuple[str, str]]]:
    try:
        chk = check_and_canonicalize(parse_statement(gold_sql, "sqlite"), catalog, None, "sqlite")
        return chk.tables, chk.columns
    except (SqlSyntaxError, UnsafeSQL):
        return set(), set()


def linker_recall(gold_tables: set[str], gold_cols: set[tuple[str, str]], linked: list[str],
                  pruned: dict[str, list[str]] | None = None) -> tuple[float, float]:
    ls = set(linked)
    t = len(gold_tables & ls) / len(gold_tables) if gold_tables else 1.0
    pruned = pruned or {}

    def kept(tc):
        return tc[0] in ls and (tc[0] not in pruned or tc[1] in pruned[tc[0]])
    c = sum(1 for tc in gold_cols if kept(tc)) / len(gold_cols) if gold_cols else 1.0
    return t, c


def _joins(expr: exp.Expression) -> set[frozenset]:
    out = set()
    for eq in expr.find_all(exp.EQ):
        if isinstance(eq.this, exp.Column) and isinstance(eq.expression, exp.Column):
            out.add(frozenset((eq.this.name.lower(), eq.expression.name.lower())))
    return out


def classify_failure(pred_sql: str | None, gold_sql: str, catalog: Catalog, exec_error: DBError | None,
                     pipeline_error: str | None = None) -> str:
    if not pred_sql:
        return F_NO_OUTPUT
    if exec_error is not None:
        return {"syntax": F_SYNTAX, "unknown_table": F_UNKNOWN_ID, "unknown_column": F_UNKNOWN_ID,
                "timeout": F_TIMEOUT}.get(exec_error.kind, F_SEMANTIC)
    try:
        p = check_and_canonicalize(parse_statement(pred_sql, "sqlite"), catalog, None, "sqlite")
        g = check_and_canonicalize(parse_statement(gold_sql, "sqlite"), catalog, None, "sqlite")
    except (SqlSyntaxError, UnsafeSQL):
        return F_SEMANTIC
    if p.issues:
        return F_UNKNOWN_ID
    if p.tables != g.tables:
        return F_WRONG_TABLE
    if _joins(p.expr) != _joins(g.expr):
        return F_WRONG_JOIN
    lit = lambda e: {v.lower() for _, v in literal_predicates(e)}      # noqa: E731
    if lit(p.expr) != lit(g.expr):
        return F_WRONG_VALUE
    return F_SEMANTIC

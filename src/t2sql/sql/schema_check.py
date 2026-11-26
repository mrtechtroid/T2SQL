"""Schema check + identifier canonicalisation of a parsed query against the live catalog."""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field

from sqlglot import exp

from ..models import Catalog, OUT_OF_SCOPE, Table, UNKNOWN_COLUMN, UNKNOWN_TABLE
from .dialect import SET_OP, cte_names

_PLAIN = re.compile(r"^[a-z_][a-z0-9_]*$")


@dataclass
class Issue:
    kind: str                      # unknown_table | unknown_column | out_of_scope_table
    name: str
    suggestions: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        hint = f" (did you mean: {', '.join(self.suggestions)}?)" if self.suggestions else ""
        label = {UNKNOWN_TABLE: "no such table", UNKNOWN_COLUMN: "no such column",
                 OUT_OF_SCOPE: "table is not in the schema shown (now added)"}[self.kind]
        return f"{label}: {self.name}{hint}"


@dataclass
class CheckResult:
    expr: exp.Expression
    issues: list[Issue]
    tables: set[str]                        # real table names referenced
    columns: set[tuple[str, str]]           # (table, column) pairs resolved against the catalog


def needs_quote(name: str) -> bool:
    return not _PLAIN.match(name)


def _ident(name: str) -> exp.Identifier:
    return exp.to_identifier(name, quoted=needs_quote(name))


def closest(name: str, options: list[str], n: int = 3, cutoff: float = 0.5) -> list[str]:
    low = {o.lower(): o for o in options}
    return [low[m] for m in difflib.get_close_matches(name.lower(), list(low), n=n, cutoff=cutoff)]


def _projection_names(node: exp.Expression) -> set[str]:
    inner = node.this if isinstance(node, (exp.CTE, exp.Subquery)) else node
    names: set[str] = set()
    if isinstance(inner, SET_OP):
        inner = inner.args.get("this")
    if isinstance(inner, exp.Select):
        for p in inner.expressions:
            if not isinstance(p, exp.Star):
                names.add(p.alias_or_name.lower())
    return names


def build_alias_map(expr: exp.Expression, catalog: Catalog) -> dict[str, Table]:
    """alias-or-name (lower) -> real catalog Table for every base table in the query."""
    ctes = cte_names(expr)
    out: dict[str, Table] = {}
    for t in expr.find_all(exp.Table):
        if not isinstance(t.this, exp.Identifier) or (t.name.lower() in ctes and not t.args.get("db")):
            continue
        real = catalog.find_table(t.name)
        if real is not None:
            out[(t.alias or t.name).lower()] = real
            out.setdefault(t.name.lower(), real)
    return out


def resolve_column(col: exp.Column, alias_map: dict[str, Table]) -> tuple[Table, str] | None:
    name = col.name
    if col.table:
        tbl = alias_map.get(col.table.lower())
        real = tbl.find_column(name) if tbl else None
        return (tbl, real.name) if tbl and real else None
    seen: list[Table] = []
    for tb in alias_map.values():
        if tb not in seen:
            seen.append(tb)
    for tb in seen:
        real = tb.find_column(name)
        if real:
            return tb, real.name
    return None


def check_and_canonicalize(
    expr: exp.Expression, catalog: Catalog, allowed: set[str] | None = None, dialect: str = "sqlite",
) -> CheckResult:
    """Rewrite identifiers to the catalog's exact spelling; collect issues. For SQLite semantics an
    unresolvable double-quoted identifier is turned into a string literal (what SQLite itself does)."""
    expr = expr.copy()
    issues: list[Issue] = []
    ctes = cte_names(expr)
    derived_aliases = {s.alias.lower() for s in expr.find_all(exp.Subquery) if s.alias}
    select_aliases = {a.alias.lower() for a in expr.find_all(exp.Alias) if a.alias}
    derived_cols: set[str] = set()
    for node in list(expr.find_all(exp.CTE)) + [s for s in expr.find_all(exp.Subquery) if s.alias]:
        derived_cols |= _projection_names(node)

    seen: set[tuple[str, str]] = set()

    def add_issue(kind: str, name: str, sugg: list[str]) -> None:
        if (kind, name.lower()) not in seen:
            seen.add((kind, name.lower()))
            issues.append(Issue(kind, name, sugg))

    alias_map = build_alias_map(expr, catalog)
    used_tables: set[str] = set()
    for t in expr.find_all(exp.Table):
        if not isinstance(t.this, exp.Identifier) or (t.name.lower() in ctes and not t.args.get("db")):
            continue
        real = catalog.find_table(t.name)
        if real is None:
            add_issue(UNKNOWN_TABLE, t.name, closest(t.name, catalog.table_names))
            continue
        used_tables.add(real.name)
        if allowed is not None and real.name not in allowed:
            add_issue(OUT_OF_SCOPE, real.name, [])
        t.set("this", _ident(real.name))
        if t.args.get("db"):
            t.set("db", None)

    used_cols: set[tuple[str, str]] = set()
    real_tables = list({id(t): t for t in alias_map.values()}.values())
    for col in list(expr.find_all(exp.Column)):
        if isinstance(col.this, exp.Star):
            continue
        name = col.name
        qual = col.table.lower() if col.table else None
        if qual:
            if qual in alias_map:
                tbl = alias_map[qual]
                rc = tbl.find_column(name)
                if rc is None:
                    add_issue(UNKNOWN_COLUMN, f"{col.table}.{name}", closest(name, tbl.column_names))
                else:
                    col.set("this", _ident(rc.name))
                    used_cols.add((tbl.name, rc.name))
            elif qual in ctes or qual in derived_aliases:
                continue
            else:
                add_issue(UNKNOWN_COLUMN, f"{col.table}.{name}", closest(col.table, list(alias_map)))
            continue
        hit = resolve_column(col, alias_map)
        if hit:
            col.set("this", _ident(hit[1]))
            used_cols.add((hit[0].name, hit[1]))
        elif name.lower() in select_aliases or name.lower() in derived_cols:
            continue
        elif not real_tables and not derived_cols and not ctes:
            continue
        elif dialect == "sqlite" and isinstance(col.this, exp.Identifier) and col.this.quoted:
            col.replace(exp.Literal.string(name))
        else:
            pool = [c for tb in real_tables for c in tb.column_names]
            add_issue(UNKNOWN_COLUMN, name, closest(name, pool))
    return CheckResult(expr, issues, used_tables, used_cols)


def format_issues(issues: list[Issue]) -> str:
    return "; ".join(str(i) for i in issues)

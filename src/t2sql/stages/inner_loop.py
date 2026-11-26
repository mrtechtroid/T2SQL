"""Stage 4 - Inner loop wrapping every SQL Arctic writes: syntax -> safety -> schema -> dry run -> repair."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from sqlglot import exp

from ..context import RunContext
from ..db.base import DBError, ExecResult
from ..llm import arctic
from ..llm.client import LLMError
from ..models import (EXEC_ERROR, OUT_OF_SCOPE, SYNTAX, UNKNOWN_COLUMN, UNKNOWN_TABLE, UNSAFE)
from ..notes import Notes
from ..schema.linker import search_columns
from ..sql.dialect import (SqlSyntaxError, UnsafeSQL, clean_sql, ensure_safe_select, parse_statement,
                           to_dialect)
from ..sql.schema_check import check_and_canonicalize, closest, format_issues
from .generate import Linked, call_arctic, prune_columns, schema_text


@dataclass
class Validated:
    sql: str                               # canonical SQLite-flavoured SQL (what Arctic "meant")
    target_sql: str = ""                   # transpiled for the live engine
    ok: bool = False
    error: str = ""
    kinds: list[str] = field(default_factory=list)
    result: ExecResult | None = None       # <= row_limit preview from the dry run
    tables: set[str] = field(default_factory=set)
    columns: set[tuple[str, str]] = field(default_factory=set)
    attempts: int = 1
    history: list[dict] = field(default_factory=list)
    suggestions: str = ""
    out_of_scope: list[str] = field(default_factory=list)
    unknown_terms: list[str] = field(default_factory=list)


_KEYWORDS = set("select from where group order by having limit join on as and or not in is null like between "
                "case when then else end union all distinct count sum avg min max desc asc no such column table".split())


def nearest_from_error(ctx: RunContext, linked: Linked, error: str) -> str:
    cat = ctx.catalog
    pool = list(linked.tables) + [c for t in linked.tables for c in cat.tables[t].column_names]
    known = {p.lower() for p in pool}
    out: list[str] = []
    for tok in re.findall(r"[A-Za-z_][\w.]*", error):
        tok = tok.split(".")[-1]
        if len(tok) < 3 or tok.lower() in _KEYWORDS or tok.lower() in known:
            continue
        for m in closest(tok, pool, n=2, cutoff=0.6):
            if m not in out:
                out.append(m)
    return ", ".join(out[:6])


def validate_once(ctx: RunContext, sql: str, linked: Linked) -> Validated:
    bud = ctx.cfg.budgets
    v = Validated(sql=clean_sql(sql))
    try:
        stmt = parse_statement(v.sql, "sqlite")
        ensure_safe_select(stmt)
    except SqlSyntaxError as e:
        v.kinds, v.error = [SYNTAX], f"syntax error: {e}"
        return v
    except UnsafeSQL as e:
        v.kinds, v.error = [UNSAFE], f"rejected: {e}"
        return v

    chk = check_and_canonicalize(stmt, ctx.catalog, set(linked.tables), "sqlite")
    v.tables, v.columns = chk.tables, chk.columns
    if chk.issues:
        v.kinds = sorted({i.kind for i in chk.issues})
        v.error = format_issues(chk.issues)
        v.suggestions = ", ".join(dict.fromkeys(s for i in chk.issues for s in i.suggestions))
        v.out_of_scope = [i.name for i in chk.issues if i.kind == OUT_OF_SCOPE]
        v.unknown_terms = [i.name.split(".")[-1] for i in chk.issues if i.kind in (UNKNOWN_TABLE, UNKNOWN_COLUMN)]
        return v

    original = v.sql
    canon = chk.expr.sql("sqlite")
    # Prefer Arctic's exact text when no identifier needed rewriting; otherwise try the canonical form
    # first and fall back to the original if sqlglot's regeneration changed something the engine rejects.
    variants = [canon, original] if canon != stmt.sql("sqlite") else [original]
    first_err: tuple[str, str] | None = None
    for text in variants:
        try:
            target = to_dialect(text, "sqlite", ctx.target)
            ctx.adapter.explain(target, timeout_s=bud.statement_timeout_s)   # EXPLAIN, then a LIMITed run
            v.result = ctx.adapter.execute(target, limit=bud.row_limit, timeout_s=bud.statement_timeout_s)
            v.sql, v.target_sql, v.error, v.kinds = text, target, "", []
            break
        except SqlSyntaxError as e:
            first_err = first_err or (SYNTAX, str(e))
        except DBError as e:
            first_err = first_err or (e.kind or EXEC_ERROR, e.message)
    else:
        kind, msg = first_err or (EXEC_ERROR, "unknown error")
        v.kinds, v.error = [kind], msg
        v.suggestions = nearest_from_error(ctx, linked, msg)
        if kind in (UNKNOWN_TABLE, UNKNOWN_COLUMN):
            v.unknown_terms = re.findall(r"[A-Za-z_]\w*", msg.split(":")[-1])[-1:]
        return v
    v.ok = True
    return v


def widen_for(ctx: RunContext, linked: Linked, v: Validated) -> list[str]:
    """Unknown/out-of-scope identifiers trigger a widened keyword search over the whole catalog."""
    added = linked.widen(ctx, v.out_of_scope)
    for term in v.unknown_terms[:3]:
        for t, _c, _s in search_columns(ctx.catalog, [term], limit=4)[:2]:
            added += linked.widen(ctx, [t])
    return added


def repair_once(ctx: RunContext, question: str, evidence: str, linked: Linked, notes: Notes,
                v: Validated) -> str | None:
    prune_columns(ctx, question, linked, notes)
    hints = notes.hints() + [arctic.repair_block(v.sql, v.error, v.suggestions)]
    msgs = arctic.build_messages(schema_text(ctx, linked), question, hints, evidence)
    try:
        out = call_arctic(ctx, msgs, 1)
    except LLMError as e:
        ctx.log("arctic_error", where="repair", error=str(e)[:200])
        return None
    return out[0] if out else None


def validate_and_repair(ctx: RunContext, question: str, evidence: str, sql: str, linked: Linked,
                        notes: Notes, max_rounds: int | None = None) -> Validated:
    """Repair only on failure, never on queries that pass. 2-3 rounds; widen the schema when needed."""
    rounds = (ctx.cfg.budgets.max_repair_rounds if max_rounds is None else max_rounds) if ctx.cfg.features.repair else 0
    cur, history = sql, []
    v = validate_once(ctx, cur, linked)
    for attempt in range(1, rounds + 2):
        history.append({"attempt": attempt, "sql": v.sql, "ok": v.ok, "error": v.error, "kinds": v.kinds})
        if v.ok:
            break
        for k in v.kinds:
            ctx.fail(k, sql=v.sql[:300], error=v.error[:300])
        if attempt > rounds:
            break
        widen_for(ctx, linked, v)
        ctx.counters["repairs"] += 1
        new = repair_once(ctx, question, evidence, linked, notes, v)
        if not new:
            break
        cur = new
        v = validate_once(ctx, cur, linked)
    v.attempts, v.history = len(history), history
    ctx.log("validate", ok=v.ok, attempts=v.attempts, error=v.error[:200])
    return v

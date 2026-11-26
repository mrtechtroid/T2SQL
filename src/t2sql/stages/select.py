"""Stage 5 - Select and sanity-check: cluster by execution result, flag suspicious outputs,
probe disagreements, judge ties. Fully autonomous: no clarifying questions, always returns a best pick."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from sqlglot import exp

from ..context import RunContext
from ..db.base import DBError, ExecResult
from ..llm.orchestrator import judge_call
from ..notes import Notes
from ..sql.dialect import literal_predicates, parse_statement
from ..sql.schema_check import build_alias_map, resolve_column
from ..tools import probes
from .inner_loop import Validated

_AGG_Q = re.compile(r"\b(how many|number of|count|total|average|avg|sum of|maximum|minimum|highest|lowest)\b", re.I)


@dataclass
class Candidate:
    index: int
    v: Validated
    fingerprint: str | None = None
    flags: list[str] = field(default_factory=list)
    full: ExecResult | None = None


@dataclass
class Selection:
    winner: Candidate | None
    clusters: list[list[Candidate]]
    agreement: float = 1.0
    judged: bool = False
    reasons: list[str] = field(default_factory=list)

    @property
    def n_clean(self) -> int:
        """Distinct result sets that are not flagged as suspicious (real disagreement)."""
        return sum(1 for g in self.clusters if not g[0].flags)


def _norm(v):
    if isinstance(v, float):
        return round(v, 6)
    if isinstance(v, bytes):
        return v.hex()
    return v


def fingerprint(res: ExecResult) -> str:
    rows = sorted(repr(tuple(_norm(x) for x in r)) for r in res.rows)
    return hashlib.sha1("\n".join(rows).encode()).hexdigest()


def sanity_flags(question: str, res: ExecResult | None) -> list[str]:
    if res is None:
        return ["no_result"]
    flags: list[str] = []
    if not res.rows:
        return ["empty_result"]
    for i, name in enumerate(res.columns):
        if all(r[i] is None for r in res.rows):
            flags.append(f"all_null_column:{name}")
    if len(res.rows) == 1 and len(res.columns) == 1 and res.rows[0][0] is None:
        flags.append("null_aggregate")
    if res.truncated and _AGG_Q.search(question) and len(res.columns) == 1:
        flags.append("implausible_row_count")
    return flags


def build_candidate(ctx: RunContext, question: str, index: int, v: Validated) -> Candidate:
    c = Candidate(index, v)
    if not v.ok:
        c.flags = ["failed_validation"]
        return c
    res = v.result
    if ctx.cfg.budgets.n_candidates > 1 and ctx.cfg.features.sampling:
        try:
            if v.result is not None and not v.result.truncated:
                c.full = v.result
            else:
                c.full = ctx.adapter.execute(v.target_sql, limit=ctx.cfg.budgets.fingerprint_row_limit,
                                             timeout_s=ctx.cfg.budgets.statement_timeout_s)
            res = c.full
        except DBError:
            res = v.result
    c.fingerprint = fingerprint(res) if res is not None else None
    c.flags = sanity_flags(question, res)
    return c


def select(ctx: RunContext, question: str, cands: list[Candidate]) -> Selection:
    ok = [c for c in cands if c.v.ok and c.fingerprint]
    if not ok:
        return Selection(None, [], 0.0)
    groups: dict[str, list[Candidate]] = {}
    for c in ok:
        groups.setdefault(c.fingerprint, []).append(c)
    clusters = sorted(groups.values(), key=lambda g: (bool(g[0].flags), -len(g), g[0].index))
    best = clusters[0]
    top_key = (bool(best[0].flags), -len(best))
    tied = [g for g in clusters if (bool(g[0].flags), -len(g)) == top_key]
    sel = Selection(None, clusters, agreement=len(best) / len(ok))
    pick = best
    if len(tied) > 1:
        idx = None
        if ctx.orch is not None:
            opts = [(g[0].v.sql, g[0].v.result.preview(3, 30) if g[0].v.result else "") for g in tied[:3]]
            idx = judge_call(ctx, question, opts)
        if idx is not None:
            pick, sel.judged = tied[idx], True
            sel.reasons.append("tie broken by orchestrator judge")
        else:
            sel.reasons.append("tie broken by candidate order (judge unavailable)")
    sel.winner = pick[0]
    if sel.n_clean > 1:
        sel.reasons.append(f"{sel.n_clean} distinct result sets among {len(ok)} candidates")
    return sel


# ---- disagreement / suspicious-result probing -------------------------------------------------
def _diff_columns(cands: list[Candidate]) -> list[tuple[str, str]]:
    sets = [c.v.columns for c in cands if c.v.ok]
    if len(sets) < 2:
        return []
    union, inter = set().union(*sets), set.intersection(*sets)
    return sorted(union - inter)[:6]


def column_evidence(ctx: RunContext, table: str, column: str) -> str | None:
    try:
        vals = ctx.adapter.distinct_values(table, column, n=5, timeout_s=ctx.cfg.budgets.probe_timeout_s)
        q, c = ctx.adapter.quote(table), ctx.adapter.quote(column)
        row = ctx.adapter.execute(f"SELECT COUNT(*), SUM(CASE WHEN {c} IS NULL THEN 1 ELSE 0 END) FROM {q}",
                                  limit=1, timeout_s=2.0).rows[0]
    except DBError:
        return None
    total, nulls = int(row[0] or 0), int(row[1] or 0)
    pct = f"{100 * nulls // total}% NULL" if total else "empty table"
    shown = ", ".join(repr(v) if not isinstance(v, str) else f"'{v[:30]}'" for v in vals)
    return f"Hint: column {table}.{column} holds values like {shown}; {pct}."


def diagnose_empty(ctx: RunContext, sql: str) -> list[str]:
    """For `WHERE col = 'x'` style filters: does 'x' exist in col? If not, where is it stored?"""
    out: list[str] = []
    try:
        expr = parse_statement(sql, "sqlite")
    except Exception:
        return out
    amap = build_alias_map(expr, ctx.catalog)
    for col, lit in literal_predicates(expr)[:4]:
        hit = resolve_column(col, amap)
        if not hit:
            continue
        tbl, cname = hit
        try:
            exact = [v for v in ctx.adapter.value_matches(tbl.name, cname, lit, n=3) if str(v) == lit]
        except DBError:
            continue
        if exact:
            continue
        res = probes.find_value(ctx, lit, [tbl.name]) if lit else None
        if res and res.data["hits"]:
            h = res.data["hits"][0]
            out.append(f"Hint: the filter value '{lit}' is stored as "
                       + ", ".join(f"'{v}'" for v in h.values) + f" in {h.table}.{h.column}.")
        else:
            wide = probes.find_value(ctx, lit, None)
            if wide.data["hits"]:
                h = wide.data["hits"][0]
                out.append(f"Hint: '{lit}' is not stored in {tbl.name}.{cname}; it appears in "
                           f"{h.table}.{h.column} as " + ", ".join(f"'{v}'" for v in h.values) + ".")
            else:
                out.append(f"Hint: '{lit}' does not appear as a value in {tbl.name}.{cname}.")
    return out


def gather_evidence(ctx: RunContext, sel: Selection, cands: list[Candidate], notes: Notes) -> int:
    """Return the number of new hints added to `notes`."""
    before = len(notes.extra_hints)
    if sel.winner and any(f in ("empty_result", "null_aggregate") or f.startswith("all_null")
                          for f in sel.winner.flags):
        for h in diagnose_empty(ctx, sel.winner.v.sql):
            if h not in notes.extra_hints:
                notes.extra_hints.append(h)
    if sel.n_clean > 1:
        reps = [g[0] for g in sel.clusters if not g[0].flags]
        for t, c in _diff_columns(reps):
            ev = column_evidence(ctx, t, c)
            if ev and ev not in notes.extra_hints:
                notes.extra_hints.append(ev)
    return len(notes.extra_hints) - before

"""Deterministic probes (no model): describe, sample, column search, value search, join checks."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..db.base import DBError
from ..models import Catalog, Table
from ..notes import JoinEvidence, ValueEvidence
from ..schema.linker import search_columns as _search_columns
from ..schema.render import fmt_value, get_samples

if TYPE_CHECKING:
    from ..context import RunContext

_GENERIC_SUFFIX = re.compile(r"\s+(county|city|state|school|district|university|college|inc|ltd|co)\.?$", re.I)
_TEXTY = {"TEXT", "DATE", "DATETIME"}


@dataclass
class ProbeResult:
    ok: bool
    text: str                                   # compact, shown to the orchestrator
    data: dict = field(default_factory=dict)    # structured, merged into Notes


def _clip(s: str, n: int = 1400) -> str:
    return s if len(s) <= n else s[: n - 1] + "…"


def resolve_table(ctx: "RunContext", name: str) -> Table | None:
    t = ctx.catalog.find_table(str(name).strip().strip('`"'))
    return t


def _probe_timeout(ctx: "RunContext") -> float:
    t = ctx.cfg.budgets.probe_timeout_s
    dl = getattr(ctx, "deadline", None)
    return max(0.2, min(t, dl.remaining())) if dl else t


def describe_table(ctx: "RunContext", table: str) -> ProbeResult:
    t = resolve_table(ctx, table)
    if t is None:
        return ProbeResult(False, f"unknown table {table!r}. Tables: {', '.join(ctx.catalog.table_names[:40])}")
    n = ctx.adapter.count_rows(t.name, timeout_s=min(2.0, _probe_timeout(ctx)))
    samples = get_samples(ctx, t.name)
    fk_of = {c: f"{fk.ref_table}.{fk.ref_columns[i] if i < len(fk.ref_columns) else '?'}"
             for fk in t.foreign_keys for i, c in enumerate(fk.columns)}
    parts = []
    for c in t.columns:
        bits = [f"{c.name} {c.type.lower()}"]
        if c.name in t.primary_key:
            bits.append("pk")
        if c.name in fk_of:
            bits.append(f"-> {fk_of[c.name]}")
        if samples.get(c.name):
            bits.append("e.g. " + ", ".join(fmt_value(v, 24) for v in samples[c.name]))
        parts.append(" ".join(bits))
    head = f"{t.name} ({n if n is not None else '?'} rows)"
    return ProbeResult(True, _clip(head + ": " + "; ".join(parts)), {"kind": "describe", "table": t.name})


def sample_rows(ctx: "RunContext", table: str, n: int = 3) -> ProbeResult:
    t = resolve_table(ctx, table)
    if t is None:
        return ProbeResult(False, f"unknown table {table!r}")
    try:
        res = ctx.adapter.sample_rows(t.name, max(1, min(int(n), 5)), timeout_s=_probe_timeout(ctx))
    except DBError as e:
        return ProbeResult(False, f"error: {e.message}")
    return ProbeResult(True, _clip(res.preview(5, 30)), {"kind": "sample", "table": t.name})


def search_columns(ctx: "RunContext", keywords: list[str]) -> ProbeResult:
    hits = _search_columns(ctx.catalog, [str(k) for k in keywords], limit=12)
    if not hits:
        return ProbeResult(True, "no column names match those keywords", {"kind": "search", "hits": []})
    return ProbeResult(True, "; ".join(f"{t}.{c}" for t, c, _ in hits),
                       {"kind": "search", "hits": [(t, c) for t, c, _ in hits]})


def term_variants(term: str) -> list[str]:
    out = [term.strip()]
    stripped = _GENERIC_SUFFIX.sub("", term.strip())
    if stripped and stripped not in out:
        out.append(stripped)
    toks = sorted((w for w in re.split(r"\W+", term) if len(w) >= 4), key=len, reverse=True)
    for w in toks[:1]:
        if w not in out:
            out.append(w)
    return out


def find_value(ctx: "RunContext", term: str, tables: list[str] | None = None,
               max_columns: int = 80) -> ProbeResult:
    """Where does this literal actually live (and with what spelling)? Case-insensitive substring search
    over text-like columns; falls back to looser variants if the full term finds nothing."""
    cat: Catalog = ctx.catalog
    scope = [resolve_table(ctx, t) for t in (tables or cat.table_names)]
    scope = [t for t in scope if t is not None]
    numeric = bool(re.fullmatch(r"-?\d+(\.\d+)?", term.strip()))
    cols = [(t, c) for t in scope for c in t.columns
            if c.type in _TEXTY or (numeric and c.type in ("INTEGER", "REAL"))][:max_columns]
    hits: list[ValueEvidence] = []
    for variant in term_variants(term):
        for t, c in cols:
            dl = getattr(ctx, "deadline", None)
            if dl is not None and dl.expired():
                break
            try:
                vals = ctx.adapter.value_matches(t.name, c.name, variant, n=3, timeout_s=_probe_timeout(ctx))
            except DBError:
                continue
            if vals:
                strs = [str(v) for v in vals]
                hits.append(ValueEvidence(term, t.name, c.name, strs, any(s == term for s in strs)))
        if hits:
            break
    hits.sort(key=lambda h: (not h.exact, min(len(v) for v in h.values)))
    hits = hits[:6]
    if not hits:
        return ProbeResult(True, f"'{term}' not found in any text column searched", {"kind": "values", "hits": [], "term": term})
    txt = "; ".join(f"{h.table}.{h.column}: " + ", ".join(f"'{v}'" for v in h.values) for h in hits)
    return ProbeResult(True, _clip(f"'{term}' found in {txt}"), {"kind": "values", "hits": hits, "term": term})


def distinct_values(ctx: "RunContext", table: str, column: str, contains: str | None = None) -> ProbeResult:
    t = resolve_table(ctx, table)
    c = t.find_column(column) if t else None
    if t is None or c is None:
        return ProbeResult(False, f"unknown column {table}.{column}")
    try:
        vals = ctx.adapter.distinct_values(t.name, c.name, n=10, like=contains, timeout_s=_probe_timeout(ctx))
    except DBError as e:
        return ProbeResult(False, f"error: {e.message}")
    return ProbeResult(True, f"{t.name}.{c.name}: " + (", ".join(fmt_value(v, 30) for v in vals) or "(no values)"),
                       {"kind": "distinct", "table": t.name, "column": c.name, "values": vals})


def check_join(ctx: "RunContext", lt: str, lc: str, rt: str, rc: str) -> ProbeResult:
    a, b = resolve_table(ctx, lt), resolve_table(ctx, rt)
    ca, cb = (a.find_column(lc) if a else None), (b.find_column(rc) if b else None)
    if not (a and b and ca and cb):
        return ProbeResult(False, f"unknown table/column in {lt}.{lc} = {rt}.{rc}")
    try:
        matched, sampled = ctx.adapter.join_overlap(a.name, ca.name, b.name, cb.name,
                                                    timeout_s=_probe_timeout(ctx))
    except DBError as e:
        return ProbeResult(False, f"error: {e.message}")
    ratio = matched / sampled if sampled else 0.0
    ev = JoinEvidence(f"{a.name}.{ca.name}", f"{b.name}.{cb.name}", ratio, "probe")
    verdict = "good key overlap" if ratio >= 0.5 else "poor key overlap — probably not a real join"
    return ProbeResult(True, f"{ev.left} = {ev.right}: {matched}/{sampled} sampled keys match ({verdict})",
                       {"kind": "join", "evidence": ev, "good": ratio >= 0.5})


def fk_edges(catalog: Catalog, tables: list[str]) -> list[JoinEvidence]:
    names = {t.lower() for t in tables}
    out = []
    for n in tables:
        t = catalog.find_table(n)
        for fk in (t.foreign_keys if t else []):
            if fk.ref_table.lower() in names:
                for i, c in enumerate(fk.columns):
                    rc = fk.ref_columns[i] if i < len(fk.ref_columns) else "?"
                    out.append(JoinEvidence(f"{t.name}.{c}", f"{fk.ref_table}.{rc}", None, "fk"))
    return out


def heuristic_join_candidates(catalog: Catalog, tables: list[str], limit: int = 6) -> list[tuple[str, str, str, str]]:
    """Undeclared join candidates: same column name in two tables, or `<table>_id`/`<table>id` style keys."""
    ts = [catalog.find_table(n) for n in tables]
    ts = [t for t in ts if t]
    declared = {frozenset((e.left.lower(), e.right.lower())) for e in fk_edges(catalog, [t.name for t in ts])}
    out: list[tuple[str, str, str, str]] = []
    for i, a in enumerate(ts):
        for b in ts[i + 1:]:
            for ca in a.columns:
                for cb in b.columns:
                    same = ca.name.lower() == cb.name.lower() and ca.name.lower() not in ("name", "description", "date", "type", "status", "year")
                    ref = (cb.name.lower() in (f"{a.name.lower()}_id", f"{a.name.lower()}id") and ca.name in a.primary_key) or \
                          (ca.name.lower() in (f"{b.name.lower()}_id", f"{b.name.lower()}id") and cb.name in b.primary_key)
                    if (same or ref) and ca.type == cb.type:
                        key = frozenset((f"{a.name}.{ca.name}".lower(), f"{b.name}.{cb.name}".lower()))
                        if key not in declared:
                            out.append((a.name, ca.name, b.name, cb.name))
    return out[:limit]

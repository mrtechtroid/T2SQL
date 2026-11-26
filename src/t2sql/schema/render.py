"""Render the linked schema in the CREATE TABLE layout Arctic/OmniSQL were trained on."""
from __future__ import annotations

import re
from typing import TYPE_CHECKING

from ..models import Table

if TYPE_CHECKING:
    from ..context import RunContext

_PLAIN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_RESERVED = set("""order group index table key select from where values default check column references
primary foreign unique desc asc limit offset join left right inner outer union all as on by in is not
null and or case when then else end like between exists having distinct set update delete insert create
drop alter to with""".split())


def fmt_ident(name: str) -> str:
    return name if _PLAIN.match(name) and name.lower() not in _RESERVED else f"`{name}`"


def fmt_value(v, max_len: int = 40) -> str:
    if isinstance(v, bytes):
        return "<bytes>"
    if isinstance(v, (int, float)):
        return repr(v)
    s = str(v).replace("\n", " ")
    if len(s) > max_len:
        s = s[: max_len - 1] + "…"
    return "'" + s.replace("'", "''") + "'"


def get_samples(ctx: "RunContext", table: str) -> dict[str, list]:
    """Up to k distinct non-null example values per column (1 scan query + targeted top-ups)."""
    cache = ctx.sample_cache
    if table in cache:
        return cache[table]
    k = ctx.cfg.budgets.sample_values_per_col
    t = ctx.catalog.tables[table]
    out: dict[str, list] = {c.name: [] for c in t.columns}
    try:
        res = ctx.adapter.execute(f"SELECT * FROM {ctx.adapter.quote(table)}", limit=200,
                                  timeout_s=ctx.cfg.budgets.probe_timeout_s)
        for row in res.rows:
            for name, v in zip(res.columns, row):
                bucket = out.get(name)
                if bucket is not None and v is not None and len(bucket) < k and v not in bucket \
                        and not isinstance(v, bytes):
                    bucket.append(v)
    except Exception:
        pass
    topped = 0
    for c in t.columns:
        if len(out[c.name]) < k and c.type != "BLOB" and topped < 20:
            topped += 1
            try:
                out[c.name] = ctx.adapter.distinct_values(table, c.name, n=k,
                                                          timeout_s=ctx.cfg.budgets.probe_timeout_s)
            except Exception:
                pass
    cache[table] = out
    return out


def render_create_table(t: Table, samples: dict[str, list] | None = None,
                        comments: dict[str, str] | None = None, keep: set[str] | None = None) -> str:
    samples, comments = samples or {}, comments or {}
    cols = [c for c in t.columns if keep is None or c.name in keep]
    names = {c.name for c in cols}
    items: list[tuple[str, str]] = []                      # (definition, trailing comment)
    for c in cols:
        note = []
        if comments.get(c.name):
            note.append(comments[c.name])
        vals = samples.get(c.name) or []
        if vals:
            note.append("example: [" + ", ".join(fmt_value(v) for v in vals) + "]")
        items.append((f"{fmt_ident(c.name)} {c.type}", ", ".join(note)))
    if t.primary_key and set(t.primary_key) <= names:
        items.append((f"PRIMARY KEY ({', '.join(fmt_ident(p) for p in t.primary_key)})", ""))
    for fk in t.foreign_keys:
        if set(fk.columns) <= names:
            refs = f"({', '.join(fmt_ident(c) for c in fk.ref_columns)})" if fk.ref_columns else ""
            items.append((f"FOREIGN KEY ({', '.join(fmt_ident(c) for c in fk.columns)}) "
                          f"REFERENCES {fmt_ident(fk.ref_table)}{refs}", ""))
    lines = []
    for i, (definition, note) in enumerate(items):
        comma = "," if i < len(items) - 1 else ""
        lines.append(f"    {definition}{comma}" + (f" -- {note}" if note else ""))
    return f"CREATE TABLE {fmt_ident(t.name)} (\n" + "\n".join(lines) + "\n);"


def render_schema(ctx: "RunContext", tables: list[str], keep: dict[str, set[str]] | None = None) -> str:
    out = []
    for name in tables:
        t = ctx.catalog.tables[name]
        comments = ctx.glossary.column_comments(name)
        out.append(render_create_table(t, get_samples(ctx, name), comments,
                                       (keep or {}).get(name)))
    return "\n\n".join(out)

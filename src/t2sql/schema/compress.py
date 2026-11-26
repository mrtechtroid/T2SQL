"""Compact catalog view for the orchestrator: group sharded tables, names + short types only."""
from __future__ import annotations

import re
from collections import defaultdict

from ..models import Catalog, Table

_SHARD = re.compile(r"^(?P<stem>.*?[A-Za-z])[_-]?(?P<suffix>\d{4,}|\d{1,3}(?:[_-]\d+)*)$")
_ABBR = {"INTEGER": "int", "TEXT": "text", "REAL": "real", "DATE": "date", "DATETIME": "ts", "BLOB": "blob"}


def shard_groups(catalog: Catalog, min_size: int = 3) -> dict[str, list[str]]:
    """stem -> [table names] for families like events_20240101 / events_20240102 with equal columns."""
    fam: dict[tuple, list[str]] = defaultdict(list)
    for t in catalog.tables.values():
        m = _SHARD.match(t.name)
        if m:
            fam[(m.group("stem"), tuple(c.name.lower() for c in t.columns))].append(t.name)
    return {stem: sorted(names) for (stem, _), names in fam.items() if len(names) >= min_size}


def _line(t: Table, max_cols: int) -> str:
    cols = []
    for c in t.columns[:max_cols]:
        flag = " pk" if c.name in t.primary_key else ""
        cols.append(f"{c.name} {_ABBR.get(c.type, c.type.lower())}{flag}")
    more = len(t.columns) - max_cols
    return f"{t.name}({', '.join(cols)}{f', +{more} more' if more > 0 else ''})"


def compress_catalog(catalog: Catalog, max_cols: int = 30, max_chars: int = 12000) -> tuple[str, dict[str, list[str]]]:
    groups = shard_groups(catalog)
    grouped = {n for names in groups.values() for n in names}
    lines: list[str] = []
    for stem, names in sorted(groups.items()):
        rep = catalog.tables[names[-1]]
        lines.append(f"{stem}_* [{len(names)} sharded tables {names[0]}..{names[-1]}] -> "
                     + _line(rep, max_cols).split("(", 1)[1].rstrip(")"))
    for t in catalog.tables.values():
        if t.name not in grouped:
            lines.append(_line(t, max_cols))
    text = "\n".join(lines)
    if len(text) > max_chars:                       # very wide catalogs: names only
        lines = [f"{t.name}({', '.join(c.name for c in t.columns[:12])}{'…' if len(t.columns) > 12 else ''})"
                 for t in catalog.tables.values() if t.name not in grouped]
        text = "\n".join(lines)[:max_chars]
    return text, groups

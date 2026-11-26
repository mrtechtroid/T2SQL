"""Deterministic lexical schema linking and keyword search over column names (no model)."""
from __future__ import annotations

import difflib
import re

from ..models import Catalog

_STOP = set("""a an the of in on for to from by with and or is are was were be been what which who whom
how many much show list give find me all each per their its that this those these at as it do does did
has have had than then there between over under into out up down more most less least top number total
name names""".split())


def stem(w: str) -> str:
    for suf, rep in (("ies", "y"), ("sses", "ss"), ("ing", ""), ("es", ""), ("s", "")):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)] + rep
    return w


def tokens(text: str, drop_stop: bool = True) -> list[str]:
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)          # camelCase
    words = [w.lower() for w in re.split(r"[^A-Za-z0-9]+", text) if w]
    return [stem(w) for w in words if not (drop_stop and w.lower() in _STOP)]


def score_tables(question: str, catalog: Catalog) -> dict[str, float]:
    q = set(tokens(question))
    scores: dict[str, float] = {}
    for t in catalog.tables.values():
        s = 0.0
        tt = set(tokens(t.name, drop_stop=False))
        s += 3.0 * len(tt & q)
        if not tt & q:
            for w in tt:
                if difflib.get_close_matches(w, list(q), n=1, cutoff=0.85):
                    s += 2.0
        col_hits = 0
        for c in t.columns:
            ct = set(tokens(c.name, drop_stop=False))
            if ct and ct <= q | tt:
                col_hits += 1 if ct & q else 0
        s += min(col_hits, 6) * 1.0
        scores[t.name] = s
    return scores


def lexical_link(question: str, catalog: Catalog, top_k: int = 6, expand_fk: bool = True) -> list[str]:
    scores = score_tables(question, catalog)
    ranked = [n for n, s in sorted(scores.items(), key=lambda kv: -kv[1]) if s > 0][:top_k]
    if expand_fk:
        for n in list(ranked[:3]):
            for nb in sorted(catalog.fk_neighbors(n)):
                if nb not in ranked:
                    ranked.append(nb)
    return ranked[: top_k + 3]


def search_columns(catalog: Catalog, keywords: list[str], limit: int = 15) -> list[tuple[str, str, float]]:
    """Fuzzy keyword search over column (and table) names."""
    kws = [k for kw in keywords for k in (tokens(kw) or [kw.lower()])]
    hits: list[tuple[str, str, float]] = []
    for t in catalog.tables.values():
        ttoks = set(tokens(t.name, drop_stop=False))
        for c in t.columns:
            ctoks = set(tokens(c.name, drop_stop=False)) | ttoks
            s = 0.0
            for k in kws:
                if k in ctoks:
                    s += 2.0
                elif any(k in w or w in k for w in ctoks if len(w) > 2 and len(k) > 2):
                    s += 1.0
                elif difflib.get_close_matches(k, list(ctoks), n=1, cutoff=0.8):
                    s += 1.0
            if s:
                hits.append((t.name, c.name, s))
    hits.sort(key=lambda h: -h[2])
    return hits[:limit]


def question_entities(question: str) -> list[dict]:
    """Regex fallback for value-like entities: quoted spans, numbers with context, Capitalised runs."""
    ents: list[dict] = []
    seen: set[str] = set()

    def add(text: str, kind: str = "value") -> None:
        t = text.strip(" ,.?;:")
        if t and t.lower() not in seen and t.lower() not in _STOP:
            seen.add(t.lower())
            ents.append({"text": t, "kind": kind})

    for m in re.finditer(r"'([^']{1,60})'|\"([^\"]{1,60})\"", question):
        add(m.group(1) or m.group(2))
    words = question.split()
    run: list[str] = []
    for i, w in enumerate(words + [""]):
        clean = w.strip(",.?;:()'\"")
        if clean[:1].isupper() and not (i == 0 and clean.lower() in _STOP | {"which", "what", "who", "list"}):
            run.append(clean)
        else:
            if run:
                add(" ".join(run))
            run = []
    return ents

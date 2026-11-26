"""Benchmark loaders. All supported suites are normalised to Example(db_id, question, evidence, gold_sql).

Works with the official BIRD / Spider releases and with the unified OmniSQL evaluation bundle
(`seeklhy/OmniSQL-datasets`, the same data Arctic-Text2SQL-R1 reports on: BIRD dev, Spider dev/test,
Spider2.0-SQLite, Spider-DK, Spider-Syn, Spider-Realistic, EHRSQL, ScienceBenchmark).
Paths are configured per benchmark in configs/benchmarks.yaml.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import yaml

_Q = ("question", "Question", "question_text")
_EV = ("evidence", "external_knowledge", "knowledge")
_GOLD = ("SQL", "sql", "query", "gold_sql", "gold", "Query")


@dataclass
class BenchSpec:
    name: str
    data_file: str
    db_root: str
    use_evidence: bool = False        # BIRD-style external knowledge goes in the question slot
    order_sensitive: bool = False     # compare as ordered lists when gold has ORDER BY (Spider-style)
    eval_timeout_s: float = 30.0
    notes: str = ""


@dataclass
class Example:
    id: str
    db_id: str
    question: str
    evidence: str
    gold_sql: str
    db_path: str
    meta: dict = field(default_factory=dict)


def load_specs(path: str | Path) -> dict[str, BenchSpec]:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    base = Path(path).resolve().parent
    out = {}
    for name, d in raw.items():
        d = dict(d)
        d["data_file"] = str((base / d["data_file"]).resolve()) if not Path(d["data_file"]).is_absolute() else d["data_file"]
        d["db_root"] = str((base / d["db_root"]).resolve()) if not Path(d["db_root"]).is_absolute() else d["db_root"]
        out[name] = BenchSpec(name=name, **d)
    return out


def resolve_db(db_root: str | Path, db_id: str) -> str:
    root = Path(db_root)
    for cand in (root / db_id / f"{db_id}.sqlite", root / db_id / f"{db_id}.db", root / f"{db_id}.sqlite",
                 root / f"{db_id}.db", root / db_id / f"{db_id}.sqlite3"):
        if cand.exists():
            return str(cand)
    found = sorted((root / db_id).glob("*.sqlite")) + sorted((root / db_id).glob("*.db")) if (root / db_id).is_dir() else []
    if found:
        return str(found[0])
    raise FileNotFoundError(f"no SQLite file for db_id={db_id!r} under {root}")


def _pick(d: dict, keys: tuple[str, ...], default: str = "") -> str:
    for k in keys:
        if d.get(k):
            return str(d[k])
    return default


def read_records(path: str | Path) -> list[dict]:
    text = Path(path).read_text()
    if str(path).endswith(".jsonl"):
        return [json.loads(l) for l in text.splitlines() if l.strip()]
    data = json.loads(text)
    return data if isinstance(data, list) else data.get("data", [])


def load_benchmark(spec: BenchSpec, limit: int | None = None, offset: int = 0,
                   db_ids: set[str] | None = None) -> list[Example]:
    out: list[Example] = []
    for i, r in enumerate(read_records(spec.data_file)):
        if db_ids and r.get("db_id") not in db_ids:
            continue
        out.append(Example(
            id=str(r.get("question_id", r.get("id", i))), db_id=r["db_id"], question=_pick(r, _Q),
            evidence=_pick(r, _EV) if spec.use_evidence else "", gold_sql=_pick(r, _GOLD),
            db_path=resolve_db(spec.db_root, r["db_id"]),
            meta={k: r[k] for k in ("difficulty", "sql_complexity", "question_style") if k in r}))
    out = out[offset:]
    return out[:limit] if limit else out

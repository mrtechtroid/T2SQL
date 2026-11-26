#!/usr/bin/env python3
"""Scan an extracted benchmark bundle (e.g. OmniSQL-datasets data.zip) and print benchmarks.yaml entries.
    python scripts/inspect_bundle.py data/            # prints YAML you can paste into configs/benchmarks.yaml
A data file qualifies when it is a JSON/JSONL list of records with db_id + question. Its db_root is the
directory (anywhere under the bundle) that contains <db_id>/<db_id>.sqlite for the records' db_ids.
"""
import json
import sys
from pathlib import Path


def first_records(p: Path, k=20):
    try:
        if p.suffix == ".jsonl":
            with p.open() as f:
                return [json.loads(next(f)) for _ in range(k)]
        data = json.loads(p.read_text())
        return (data if isinstance(data, list) else data.get("data", []))[:k]
    except Exception:
        return []


def main(root: str):
    root_p = Path(root).resolve()
    sqlite_dirs = {}
    for f in list(root_p.rglob("*.sqlite")) + list(root_p.rglob("*.db")):
        sqlite_dirs.setdefault(f.parent.parent, set()).add(f.stem)
    print("# paste into configs/benchmarks.yaml (check names, then set use_evidence / order_sensitive)")
    for p in sorted(list(root_p.rglob("*.json")) + list(root_p.rglob("*.jsonl"))):
        if p.stat().st_size > 2e9:
            continue
        recs = first_records(p)
        if not recs or not all(isinstance(r, dict) and "db_id" in r and ("question" in r or "Question" in r) for r in recs):
            continue
        ids = {r["db_id"] for r in recs}
        roots = [d for d, names in sqlite_dirs.items() if ids <= names]
        has_ev = any(r.get("evidence") or r.get("external_knowledge") for r in recs)
        name = (p.parent.name + "_" + p.stem).lower().replace("-", "_").replace(" ", "_")
        print(f"{name}:\n  data_file: {p}\n  db_root: {roots[0] if roots else '# NOT FOUND - locate the databases folder'}"
              f"\n  use_evidence: {str(has_ev).lower()}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")

"""Command line: ask | eval | ablate | schema | serve."""
from __future__ import annotations

import argparse
import json
import sys

from .config import Features, load_config


def _cfg(args):
    over: dict = {}
    if getattr(args, "db", None):
        over["db"] = {"engine": args.engine, "path": args.db} if args.engine == "sqlite" else {"engine": args.engine, "dsn": args.db}
    elif getattr(args, "engine", None):
        over["db"] = {"engine": args.engine}
    if getattr(args, "features", None):
        over["features"] = args.features
    if getattr(args, "n", None):
        over["budgets"] = {"n_candidates": args.n}
    if getattr(args, "arctic_url", None):
        over["arctic"] = {"base_url": args.arctic_url}
    if getattr(args, "orch_url", None):
        over["orchestrator"] = {"base_url": args.orch_url}
    return load_config(args.config, over)


def cmd_ask(args) -> int:
    from .pipeline import Pipeline
    cfg = _cfg(args)
    pipe = Pipeline(cfg, orch_client=False if args.no_orchestrator else None)
    r = pipe.run(args.question, args.evidence or "")
    if args.json:
        print(json.dumps(r.to_dict(), indent=2, default=str))
        return 0 if r.ok else 1
    if not r.ok:
        print(f"FAILED: {r.error}", file=sys.stderr)
        return 1
    print(f"SQL ({cfg.db.engine}):\n{r.target_sql}\n")
    print(" | ".join(r.columns))
    for row in r.rows:
        print(" | ".join("NULL" if v is None else str(v) for v in row))
    if r.truncated:
        print("… (preview capped)")
    print(f"\nconfidence: {r.confidence}   flags: {', '.join(r.flags) or '-'}   {r.stats['latency_s']}s")
    for a in r.assumptions:
        print(f"  assumption: {a}")
    return 0


def cmd_eval(args) -> int:
    from .eval.datasets import load_specs
    from .eval.runner import evaluate
    cfg = _cfg(args)
    spec = load_specs(args.benchmarks)[args.bench]
    rep = evaluate(spec, cfg, limit=args.limit, offset=args.offset, workers=args.workers, out_dir=args.out)
    print(rep.to_markdown())
    return 0


def cmd_ablate(args) -> int:
    from .eval.datasets import load_specs
    from .eval.runner import ablate, ablation_table
    cfg = _cfg(args)
    spec = load_specs(args.benchmarks)[args.bench]
    reps = ablate(spec, cfg, mode=args.mode, limit=args.limit, workers=args.workers, out_dir=args.out)
    print(ablation_table(reps))
    return 0


def cmd_schema(args) -> int:
    from .db.factory import open_adapter
    from .schema.compress import compress_catalog
    cfg = _cfg(args)
    ad = open_adapter(cfg.db)
    print(compress_catalog(ad.catalog())[0])
    return 0


def cmd_serve(args) -> int:
    import uvicorn
    from .api import create_app
    uvicorn.run(create_app(_cfg(args)), host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="t2sql", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, db=True):
        sp.add_argument("--config", "-c", help="YAML config (see configs/default.yaml)")
        sp.add_argument("--features", choices=["v0", "v1", "v2", "v3"], help="feature preset")
        sp.add_argument("--n", type=int, help="candidates to sample (voting)")
        sp.add_argument("--arctic-url")
        sp.add_argument("--orch-url")
        if db:
            sp.add_argument("--engine", choices=["sqlite", "postgres", "mysql"], default="sqlite")
            sp.add_argument("--db", help="sqlite path, or DSN for postgres")

    a = sub.add_parser("ask", help="answer one question")
    common(a)
    a.add_argument("question")
    a.add_argument("--evidence")
    a.add_argument("--json", action="store_true")
    a.add_argument("--no-orchestrator", action="store_true", help="run with deterministic fallbacks only")
    a.set_defaults(fn=cmd_ask)

    for name, fn in (("eval", cmd_eval), ("ablate", cmd_ablate)):
        e = sub.add_parser(name, help=f"{name} on a benchmark")
        common(e, db=False)
        e.add_argument("--bench", required=True)
        e.add_argument("--benchmarks", default="configs/benchmarks.yaml")
        e.add_argument("--limit", type=int)
        e.add_argument("--offset", type=int, default=0)
        e.add_argument("--workers", type=int, default=4)
        e.add_argument("--out", default="runs")
        if name == "ablate":
            e.add_argument("--mode", choices=["minus", "ladder"], default="minus")
        e.set_defaults(fn=fn)

    s = sub.add_parser("schema", help="print the compressed catalog")
    common(s)
    s.set_defaults(fn=cmd_schema)
    v = sub.add_parser("serve", help="run the FastAPI service")
    common(v)
    v.add_argument("--host", default="127.0.0.1")
    v.add_argument("--port", type=int, default=8080)
    v.set_defaults(fn=cmd_serve)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())

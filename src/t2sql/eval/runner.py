"""Run the pipeline over a benchmark; EX, linker recall, failure breakdown, calibration, ablations."""
from __future__ import annotations

import copy
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from ..config import Config, Features
from ..db.base import DBError
from ..db.sqlite import SQLiteAdapter
from ..pipeline import Pipeline
from .datasets import BenchSpec, Example, load_benchmark
from .metrics import (classify_failure, execution_match, gold_schema_usage, has_order_by, linker_recall)

PipelineFactory = Callable[[Config], Pipeline]


@dataclass
class Report:
    name: str
    n: int
    summary: dict
    rows: list[dict]

    def to_markdown(self) -> str:
        s = self.summary
        lines = [f"# {self.name}", "",
                 f"- examples: **{s['n']}**  |  execution accuracy: **{s['ex']:.1f}%**",
                 f"- linker recall: tables **{s['table_recall']:.1f}%**, columns **{s['column_recall']:.1f}%**",
                 f"- avg latency {s['avg_latency_s']:.1f}s, Arctic calls/q {s['arctic_calls_per_q']:.2f}, "
                 f"orchestrator calls/q {s['orch_calls_per_q']:.2f}, tool calls/q {s['tool_calls_per_q']:.2f}",
                 "", "| failure type | count |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in sorted(s["failures"].items(), key=lambda kv: -kv[1])]
        lines += ["", "| confidence | n | EX % |", "|---|---|---|"]
        lines += [f"| {k} | {v['n']} | {v['ex']:.1f} |" for k, v in s["by_confidence"].items()]
        if s.get("by_difficulty"):
            lines += ["", "| difficulty | n | EX % |", "|---|---|---|"]
            lines += [f"| {k} | {v['n']} | {v['ex']:.1f} |" for k, v in s["by_difficulty"].items()]
        return "\n".join(lines) + "\n"


def _exec_full(adapter: SQLiteAdapter, sql: str, timeout: float):
    return adapter.execute(sql, limit=None, timeout_s=timeout).rows


def evaluate_example(pipe: Pipeline, spec: BenchSpec, ex: Example) -> dict:
    adapter = SQLiteAdapter(ex.db_path)
    try:
        t0 = time.monotonic()
        try:
            res = pipe.run(ex.question, ex.evidence, adapter=adapter)
        except Exception as e:                                  # one bad example must not kill a run
            from ..pipeline import PipelineResult
            res = PipelineResult(ex.question, False, error=f"{type(e).__name__}: {e}")
        latency = time.monotonic() - t0
        cat = adapter.catalog()
        gold_t, gold_c = gold_schema_usage(ex.gold_sql, cat)
        tr, cr = linker_recall(gold_t, gold_c, res.linked_tables, res.stats.get("pruned"))
        correct, err, gold_err = False, None, None
        try:
            gold_rows = _exec_full(adapter, ex.gold_sql, spec.eval_timeout_s)
        except DBError as e:
            gold_rows, gold_err = None, e
        if res.sql and gold_rows is not None:
            try:
                pred_rows = _exec_full(adapter, res.sql, spec.eval_timeout_s)
                correct = execution_match(pred_rows, gold_rows,
                                          spec.order_sensitive and has_order_by(ex.gold_sql))
            except DBError as e:
                err = e
        failure = None if correct else classify_failure(res.sql or None, ex.gold_sql, cat, err, res.error)
        return {"id": ex.id, "db_id": ex.db_id, "question": ex.question, "gold_sql": ex.gold_sql,
                "pred_sql": res.sql, "correct": correct, "failure": failure, "gold_error": str(gold_err) if gold_err else None,
                "confidence": res.confidence, "flags": res.flags, "linked_tables": res.linked_tables,
                "table_recall": tr, "column_recall": cr, "latency_s": latency, "stats": res.stats,
                "error": res.error, "pipeline_failures": [f["kind"] for f in res.failures], "meta": ex.meta}
    finally:
        adapter.close()


def summarize(rows: list[dict]) -> dict:
    n = len(rows) or 1
    pct = lambda x: 100.0 * x / n                       # noqa: E731
    conf, diff = defaultdict(list), defaultdict(list)
    for r in rows:
        conf[r["confidence"]].append(r["correct"])
        d = r["meta"].get("difficulty") or r["meta"].get("sql_complexity")
        if d:
            diff[d].append(r["correct"])
    agg = lambda g: {k: {"n": len(v), "ex": 100.0 * sum(v) / len(v)} for k, v in g.items()}   # noqa: E731
    stat = lambda key: sum(r["stats"].get(key, 0) for r in rows) / n                          # noqa: E731
    return {"n": len(rows), "ex": pct(sum(r["correct"] for r in rows)),
            "table_recall": pct(sum(r["table_recall"] for r in rows)),
            "column_recall": pct(sum(r["column_recall"] for r in rows)),
            "failures": dict(Counter(r["failure"] for r in rows if not r["correct"])),
            "by_confidence": agg(conf), "by_difficulty": agg(diff),
            "avg_latency_s": sum(r["latency_s"] for r in rows) / n,
            "arctic_calls_per_q": stat("arctic_calls"), "orch_calls_per_q": stat("orch_calls"),
            "tool_calls_per_q": stat("tool_calls")}


def evaluate(spec: BenchSpec, cfg: Config, *, limit: int | None = None, offset: int = 0, workers: int = 4,
             out_dir: str | Path | None = None, label: str | None = None,
             pipeline_factory: PipelineFactory = Pipeline, progress: bool = True,
             db_ids: set[str] | None = None) -> Report:
    examples = load_benchmark(spec, limit, offset, db_ids)
    pipe = pipeline_factory(cfg)
    rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {pool.submit(evaluate_example, pipe, spec, ex): ex for ex in examples}
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if progress and i % 10 == 0:
                done = sum(r["correct"] for r in rows)
                print(f"[{label or spec.name}] {i}/{len(examples)} EX so far {100 * done / i:.1f}%", flush=True)
    order = {(e.id, e.db_id): i for i, e in enumerate(examples)}
    rows.sort(key=lambda r: order.get((r["id"], r["db_id"]), 0))
    report = Report(label or spec.name, len(rows), summarize(rows), rows)
    if out_dir:
        d = Path(out_dir) / (label or spec.name)
        d.mkdir(parents=True, exist_ok=True)
        (d / "predictions.jsonl").write_text("\n".join(json.dumps(r, default=str) for r in rows))
        (d / "report.json").write_text(json.dumps(report.summary, indent=2))
        (d / "report.md").write_text(report.to_markdown())
    return report


# ---- ablations: order follows the design document --------------------------------------------
def ablation_configs(base: Config, mode: str = "minus") -> dict[str, Config]:
    """`ladder`: v0 -> v1 -> v2 -> v3 (build order). `minus`: full system minus one block, in the document's
    ablation order: exploration+sub-questions, sampling+voting, repair retries."""
    def variant(**feat) -> Config:
        c = copy.deepcopy(base)
        for k, v in feat.items():
            setattr(c.features, k, v)
        return c
    if mode == "ladder":
        out = {}
        for v in ("v0", "v1", "v2", "v3"):
            c = copy.deepcopy(base)
            c.features = Features.preset(v)
            if v == "v3" and c.budgets.n_candidates == 1:
                c.budgets.n_candidates = 5
            out[v] = c
        return out
    full = copy.deepcopy(base)
    full.features = Features.preset("v3")
    if full.budgets.n_candidates == 1:
        full.budgets.n_candidates = 5
    no_explore = copy.deepcopy(full)
    no_explore.features.learn = no_explore.features.subquestions = no_explore.features.value_probe = False
    no_sampling = copy.deepcopy(full)
    no_sampling.features.sampling = no_sampling.features.disagreement = False
    no_repair = copy.deepcopy(full)
    no_repair.features.repair = False
    return {"full": full, "minus_exploration": no_explore, "minus_sampling_voting": no_sampling,
            "minus_repair": no_repair}


def ablate(spec: BenchSpec, base: Config, mode: str = "minus", **kw) -> dict[str, Report]:
    reports = {name: evaluate(spec, cfg, label=f"{spec.name}__{name}", **kw)
               for name, cfg in ablation_configs(base, mode).items()}
    return reports


def ablation_table(reports: dict[str, Report]) -> str:
    head = "| variant | EX % | table recall % | avg latency s | Arctic calls/q | failures |\n|---|---|---|---|---|---|\n"
    return head + "\n".join(
        f"| {k.split('__')[-1]} | {r.summary['ex']:.1f} | {r.summary['table_recall']:.1f} | "
        f"{r.summary['avg_latency_s']:.1f} | {r.summary['arctic_calls_per_q']:.2f} | "
        f"{', '.join(f'{a}:{b}' for a, b in sorted(r.summary['failures'].items()))} |" for k, r in reports.items())

"""End-to-end orchestration: Orient -> Learn -> Generate -> (inner loop) -> Select -> Return."""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from .config import Config
from .context import Deadline, RunContext
from .db.base import DBAdapter
from .db.factory import open_adapter
from .glossary import Glossary
from .llm.client import ChatClient, LLMError, OpenAICompatClient
from .notes import Notes
from .sql.dialect import literal_predicates, parse_statement
from .sql.schema_check import build_alias_map, resolve_column
from .stages.generate import Linked, call_arctic, generate, prune_columns, schema_text
from .stages.inner_loop import Validated, validate_and_repair
from .stages.learn import learn
from .stages.orient import Orient, orient
from .stages.select import (Candidate, Selection, build_candidate, gather_evidence, select)
from .llm import arctic
from .tools.probes import ProbeResult


@dataclass
class PipelineResult:
    question: str
    ok: bool
    sql: str = ""                         # SQLite-flavoured (Arctic's dialect)
    target_sql: str = ""                  # what actually ran on the live engine
    columns: list[str] = field(default_factory=list)
    rows: list[list] = field(default_factory=list)
    truncated: bool = False
    confidence: str = "low"               # high | medium | low
    assumptions: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    linked_tables: list[str] = field(default_factory=list)
    n_candidates: int = 0
    agreement: float = 0.0
    error: str | None = None
    stats: dict = field(default_factory=dict)
    trace: list[dict] = field(default_factory=list)
    failures: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["rows"] = [[_jsonable(v) for v in r] for r in self.rows]
        return d


def _jsonable(v):
    if v is None or isinstance(v, (str, int, float, bool)):
        return v
    if isinstance(v, bytes):
        return v.hex()
    return str(v)


def _assumptions(ctx: RunContext, notes: Notes, sql: str) -> list[str]:
    out = [r for r in notes.resolutions]
    out += [f"Unresolved ambiguity (best interpretation chosen): {a}" for a in notes.ambiguities
            if not notes.resolutions]
    try:
        expr = parse_statement(sql, "sqlite")
        amap = build_alias_map(expr, ctx.catalog)
        for col, lit in literal_predicates(expr)[:6]:
            hit = resolve_column(col, amap)
            if hit and any(v.table == hit[0].name and v.column == hit[1] for v in notes.values):
                out.append(f"Filter {hit[0].name}.{hit[1]} uses '{lit}' (value verified in the data).")
            elif hit:
                out.append(f"Filter {hit[0].name}.{hit[1]} uses '{lit}' (not independently verified).")
    except Exception:
        pass
    return out


def _confidence(sel: Selection, notes: Notes, flags: list[str], ok: bool) -> str:
    if not ok or flags:
        return "low"
    unresolved = bool(notes.ambiguities and not notes.resolutions) or bool(notes.ungrounded)
    if sel.agreement >= 0.6 and not unresolved and sel.n_clean <= 1:
        return "high"
    return "medium" if sel.agreement >= 0.5 or sel.n_clean <= 1 else "low"


class Pipeline:
    def __init__(self, cfg: Config, arctic_client: ChatClient | None = None,
                 orch_client: ChatClient | None | bool = None, glossary: Glossary | None = None,
                 clock: Callable[[], float] = time.monotonic):
        self.cfg = cfg
        self.arctic = arctic_client or OpenAICompatClient(cfg.arctic)
        # None -> HTTP client from cfg; False -> no orchestrator (fully deterministic fallbacks)
        self.orch = None if orch_client is False else (
            orch_client if orch_client is not None else OpenAICompatClient(cfg.orchestrator))
        self.glossary = glossary or Glossary.load(cfg.glossary_path)
        self.clock = clock

    # ------------------------------------------------------------------------------------------
    def run(self, question: str, evidence: str = "", adapter: DBAdapter | None = None) -> PipelineResult:
        own = adapter is None
        adapter = adapter or open_adapter(self.cfg.db)
        ctx = RunContext(self.cfg, adapter, self.arctic, self.orch, self.glossary, self.clock)
        try:
            res = self._run(ctx, question, evidence)
        except LLMError as e:
            res = PipelineResult(question, False, error=f"model endpoint error: {e}")
        finally:
            if own:
                adapter.close()
        res.trace, res.failures = ctx.trace, ctx.failures
        res.stats = {**res.stats, "latency_s": round(self.clock() - ctx.started, 3),
                     "arctic_calls": ctx.counters["arctic_calls"], "orch_calls": ctx.counters["orch_calls"],
                     "tool_calls": ctx.counters["tool_calls"], "repairs": ctx.counters["repairs"]}
        if self.cfg.log_dir:
            Path(self.cfg.log_dir).mkdir(parents=True, exist_ok=True)
            with open(Path(self.cfg.log_dir) / "runs.jsonl", "a") as f:
                f.write(json.dumps(res.to_dict(), default=str) + "\n")
        return res

    # ------------------------------------------------------------------------------------------
    def _run(self, ctx: RunContext, question: str, evidence: str) -> PipelineResult:
        cfg, bud = self.cfg, self.cfg.budgets
        n = bud.n_candidates if cfg.features.sampling else 1

        orient_out = orient(ctx, question, evidence)
        ctx.ask_sql_fn = self._make_ask_sql(ctx, list(orient_out.candidates))
        notes = (learn(ctx, question, orient_out, evidence) if cfg.features.learn or cfg.features.value_probe
                 else Notes(linked_tables=list(orient_out.candidates), ambiguities=list(orient_out.ambiguities)))
        notes.extra_hints += [h for h in ctx.glossary.hints(question, notes.linked_tables)
                              if h not in notes.extra_hints]
        linked = Linked(list(notes.linked_tables))

        pool: list[Candidate] = []
        self._produce(ctx, question, evidence, linked, notes, n, pool)
        sel = select(ctx, question, pool)

        # suspicious / disagreeing -> gather evidence, regenerate once more, re-select over the pool
        rounds = bud.max_disagreement_rounds if cfg.features.disagreement else 0
        for _ in range(rounds):
            need = sel.winner is None or sel.winner.flags or sel.n_clean > 1
            if not need or not gather_evidence(ctx, sel, pool, notes):
                break
            ctx.log("disagreement_round", flags=sel.winner.flags if sel.winner else ["no_winner"])
            self._produce(ctx, question, evidence, linked, notes, n, pool)
            sel = select(ctx, question, pool)

        return self._finalize(ctx, question, notes, linked, pool, sel)

    def _produce(self, ctx, question, evidence, linked, notes, n, pool) -> None:
        try:
            sqls = generate(ctx, question, evidence, linked, notes, n)
        except LLMError as e:
            raise LLMError(f"Arctic generation failed: {e}") from e
        seen = {c.v.sql for c in pool}
        for sql in sqls:
            v = validate_and_repair(ctx, question, evidence, sql, linked, notes)
            if v.sql in seen and v.ok:
                continue
            seen.add(v.sql)
            pool.append(build_candidate(ctx, question, len(pool), v))

    def _make_ask_sql(self, ctx: RunContext, default_tables: list[str]):
        def ask_sql(sub_question: str, tables: list[str]) -> ProbeResult:
            if ctx.deadline is not None and ctx.deadline.remaining() < 6:
                return ProbeResult(False, "not enough time budget left for a sub-question")
            tbls = [t.name for t in (ctx.catalog.find_table(x) for x in tables) if t][:6] or default_tables[:4]
            sub = Linked(tbls)
            msgs = arctic.build_messages(schema_text(ctx, sub), sub_question, [], "")
            try:
                sqls = call_arctic(ctx, msgs, 1)
            except LLMError as e:
                return ProbeResult(False, f"SQL expert unavailable: {e}")
            if not sqls:
                return ProbeResult(False, "SQL expert returned no query")
            v = validate_and_repair(ctx, sub_question, "", sqls[0], sub, Notes(), max_rounds=1)
            if not v.ok:
                return ProbeResult(False, f"sub-query failed validation: {v.error[:200]}")
            prev = v.result.preview(5, 30) if v.result else ""
            text = f"SQL: {v.sql}\nRESULT:\n{prev}"
            return ProbeResult(True, text[:1500], {"kind": "finding",
                               "text": f"Hint: sub-result for \"{sub_question}\": " + prev.replace("\n", " ; ")[:200]})
        return ask_sql

    def _finalize(self, ctx, question, notes, linked, pool, sel: Selection) -> PipelineResult:
        ok_cands = [c for c in pool if c.v.ok]
        if sel.winner is None:
            last = pool[-1].v if pool else None
            kinds = ",".join(last.kinds) if last else "no_output"
            return PipelineResult(question, False, sql=last.sql if last else "", linked_tables=linked.tables,
                                  n_candidates=len(pool), flags=["no_valid_candidate"], confidence="low",
                                  error=(last.error if last and last.error else f"no valid SQL produced ({kinds})"))
        w = sel.winner
        res = w.v.result
        flags = [f for f in w.flags if f != "failed_validation"]
        if sel.n_clean > 1:
            flags.append("candidates_disagree")
        assumptions = _assumptions(ctx, notes, w.v.sql) + sel.reasons
        if "empty_result" in flags:
            assumptions.append("The query returned no rows; the filters may not match how the data is stored.")
        return PipelineResult(
            question, True, w.v.sql, w.v.target_sql, list(res.columns) if res else [],
            [list(r) for r in res.rows] if res else [], bool(res and res.truncated),
            _confidence(sel, notes, flags, True), assumptions, flags, list(linked.tables),
            len(pool), round(sel.agreement, 3), stats={"pruned": {t: sorted(c) for t, c in linked.keep.items()}})

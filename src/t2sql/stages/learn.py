"""Stage 2 - Learn: deterministic probes first, then a budgeted orchestrator tool loop."""
from __future__ import annotations

from ..context import Deadline, RunContext
from ..llm.orchestrator import run_tool_loop
from ..notes import Notes
from ..schema.compress import compress_catalog
from ..tools import probes
from ..tools.registry import merge_into_notes
from .orient import Orient


def _context_text(ctx: RunContext, notes: Notes, orient: Orient) -> str:
    sub = type(ctx.catalog)({n: ctx.catalog.tables[n] for n in notes.linked_tables})
    cat_text, _ = compress_catalog(sub, max_cols=20, max_chars=4000)
    lines = [f"Candidate tables:\n{cat_text}"]
    if notes.ungrounded:
        lines.append("Entities NOT yet found in the data: " + ", ".join(notes.ungrounded))
    if orient.ambiguities:
        lines.append("Ambiguities to resolve: " + "; ".join(orient.ambiguities))
    hints = notes.hints()
    if hints:
        lines.append("Evidence so far:\n" + "\n".join(hints))
    return "\n\n".join(lines)


def learn(ctx: RunContext, question: str, orient: Orient, evidence: str = "") -> Notes:
    bud, feats = ctx.cfg.budgets, ctx.cfg.features
    deadline = Deadline(bud.learn_max_seconds, ctx.clock)
    ctx.deadline = deadline
    notes = Notes(linked_tables=list(orient.candidates), ambiguities=list(orient.ambiguities))
    notes.extra_hints += ctx.glossary.hints(question, notes.linked_tables)
    cat = ctx.catalog

    # 1) declared joins are free evidence; undeclared candidates get a sample overlap check
    for j in probes.fk_edges(cat, notes.linked_tables)[:bud.learn_max_tool_calls]:
        notes.add_join(j)
    for lt, lc, rt, rc in probes.heuristic_join_candidates(cat, notes.linked_tables, limit=4):
        if deadline.expired():
            break
        ctx.counters["tool_calls"] += 1
        merge_into_notes(notes, probes.check_join(ctx, lt, lc, rt, rc))

    # 2) ground value-like entities (where does "Charleston" actually live?)
    if feats.value_probe:
        for ent in orient.entities:
            if ent.get("kind") != "value" or deadline.expired():
                continue
            ctx.counters["tool_calls"] += 1
            res = probes.find_value(ctx, ent["text"], notes.linked_tables)
            if not res.data["hits"]:                         # widen to the whole database
                res = probes.find_value(ctx, ent["text"], None)
                for h in res.data["hits"]:
                    if h.table not in notes.linked_tables:
                        notes.linked_tables.append(h.table)
                        ctx.log("widen", reason="value_found_elsewhere", table=h.table, term=ent["text"])
            merge_into_notes(notes, res)

    # 3) orchestrator loop only while something is still open
    open_items = bool(notes.ungrounded or notes.ambiguities)
    stop = "grounded"
    if feats.learn and ctx.orch is not None and open_items and not deadline.expired():
        stop = run_tool_loop(ctx, question, evidence, notes, _context_text(ctx, notes, orient), deadline)
    elif open_items:
        stop = "no_orchestrator" if ctx.orch is None else "skipped"

    if notes.ambiguities and not notes.resolutions:
        notes.resolutions = []      # unresolved: Select stage decides by execution evidence / judge
    ctx.log("learn", stop=stop, tool_calls=ctx.counters["tool_calls"], linked=notes.linked_tables,
            ungrounded=notes.ungrounded, resolutions=notes.resolutions)
    return notes

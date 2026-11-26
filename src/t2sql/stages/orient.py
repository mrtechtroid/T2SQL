"""Stage 1 - Orient: pick candidate tables (recall over precision), entities and ambiguities."""
from __future__ import annotations

from dataclasses import dataclass, field

from ..context import RunContext
from ..llm.orchestrator import orient_call
from ..schema.compress import compress_catalog
from ..schema.linker import lexical_link, question_entities


@dataclass
class Orient:
    candidates: list[str]
    entities: list[dict] = field(default_factory=list)
    ambiguities: list[str] = field(default_factory=list)
    source: str = "lexical"


def _is_small(ctx: RunContext) -> bool:
    cat = ctx.catalog
    return (len(cat.tables) <= ctx.cfg.budgets.max_tables_in_prompt
            and sum(len(t.columns) for t in cat.tables.values()) <= 300)


def _bridge(ctx: RunContext, chosen: list[str], extra: int = 2) -> list[str]:
    """Add tables that sit between two chosen tables on the FK graph (join connectivity)."""
    out = list(chosen)
    for name in ctx.catalog.table_names:
        if name in out or extra <= 0:
            continue
        if len(ctx.catalog.fk_neighbors(name) & set(chosen)) >= 2:
            out.append(name)
            extra -= 1
    return out


def orient(ctx: RunContext, question: str, evidence: str = "") -> Orient:
    cat, cap = ctx.catalog, ctx.cfg.budgets.max_tables_in_prompt
    lex = lexical_link(question, cat, top_k=6)
    entities = question_entities(question)
    result = Orient(candidates=[], entities=entities, source="lexical")

    if ctx.cfg.features.orient and ctx.orch is not None:
        text, groups = compress_catalog(cat)
        data = orient_call(ctx, question, evidence, text)
        if data:
            llm_tables: list[str] = []
            for n in data.get("candidate_tables") or []:
                n = str(n).strip().rstrip("*").rstrip("_")
                t = cat.find_table(n)
                if t is None and n in groups:                 # sharded family -> newest shard
                    t = cat.find_table(groups[n][-1])
                if t and t.name not in llm_tables:
                    llm_tables.append(t.name)
            ents = [e for e in (data.get("entities") or []) if isinstance(e, dict) and e.get("text")]
            seen = {e["text"].lower() for e in ents}
            result.entities = ents + [e for e in entities if e["text"].lower() not in seen]
            result.ambiguities = [str(a) for a in (data.get("ambiguities") or []) if str(a).strip()]
            result.candidates, result.source = llm_tables, "llm"

    base = result.candidates + [t for t in lex[:3] if t not in result.candidates]   # union favours recall
    if _is_small(ctx) or not base:
        if _is_small(ctx):
            base = base + [t for t in cat.table_names if t not in base]
        else:
            base = lex or cat.table_names[:cap]
    base = _bridge(ctx, base)
    result.candidates = base[:cap]
    ctx.log("orient", source=result.source, candidates=result.candidates,
            entities=[e["text"] for e in result.entities], ambiguities=result.ambiguities)
    return result

"""Stage 3 - Generate: build Arctic's native prompt from linked schema + evidence and sample N candidates."""
from __future__ import annotations

from dataclasses import dataclass, field

from ..context import RunContext
from ..llm import arctic
from ..llm.client import LLMError
from ..models import NO_OUTPUT
from ..notes import Notes
from ..schema.linker import tokens
from ..schema.render import render_schema


@dataclass
class Linked:
    """The schema subset shown to Arctic. Mutable: the inner loop may widen it."""
    tables: list[str]
    keep: dict[str, set[str]] = field(default_factory=dict)

    def widen(self, ctx: RunContext, names: list[str]) -> list[str]:
        added = []
        for n in names:
            t = ctx.catalog.find_table(n)
            if t and t.name not in self.tables:
                self.tables.append(t.name)
                added.append(t.name)
        if added:
            ctx.log("widen", tables=added)
        return added


def prune_columns(ctx: RunContext, question: str, linked: Linked, notes: Notes) -> None:
    """Very wide tables: keep keys, evidenced columns and best lexical matches."""
    cap = ctx.cfg.budgets.max_cols_per_table
    q = set(tokens(question))
    for name in linked.tables:
        t = ctx.catalog.tables[name]
        if len(t.columns) <= cap:
            linked.keep.pop(name, None)
            continue
        must = set(t.primary_key) | {c for fk in t.foreign_keys for c in fk.columns}
        must |= {v.column for v in notes.values if v.table == name}
        must |= {k.split(".", 1)[1] for k in notes.column_notes if k.lower().startswith(name.lower() + ".")}
        scored = sorted((c.name for c in t.columns if c.name not in must),
                        key=lambda n: -len(set(tokens(n, False)) & q))
        linked.keep[name] = (must | set(scored[: max(0, cap - len(must))]))


def schema_text(ctx: RunContext, linked: Linked) -> str:
    return render_schema(ctx, linked.tables, linked.keep)


def call_arctic(ctx: RunContext, messages: list[dict], n: int) -> list[str]:
    if ctx.arctic is None:
        raise LLMError("no Arctic client configured")
    b = ctx.cfg.budgets
    kw = {}
    if n > 1:
        kw = dict(temperature=b.sample_temperature, top_p=b.sample_top_p)
    resp = ctx.arctic.chat(messages, n=n, **kw)
    ctx.counters["arctic_calls"] += 1
    out: list[str] = []
    for ch in resp.choices:
        sql = arctic.parse_output(ch.content)
        if sql and sql not in out:
            out.append(sql)
        elif not sql:
            ctx.fail(NO_OUTPUT, detail=(ch.content or "")[-200:])
    return out


def generate(ctx: RunContext, question: str, evidence: str, linked: Linked, notes: Notes,
             n: int = 1) -> list[str]:
    prune_columns(ctx, question, linked, notes)
    msgs = arctic.build_messages(schema_text(ctx, linked), question, notes.hints(), evidence)
    ctx.log("generate", n=n, tables=linked.tables)
    return call_arctic(ctx, msgs, n)

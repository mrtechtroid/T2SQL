"""Structured evidence gathered during Learn; rendered as short hints in Arctic's question slot."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ValueEvidence:
    term: str
    table: str
    column: str
    values: list[str]
    exact: bool


@dataclass
class JoinEvidence:
    left: str            # "table.column"
    right: str
    overlap: float | None = None
    source: str = "probe"   # fk | probe | heuristic


@dataclass
class Notes:
    linked_tables: list[str] = field(default_factory=list)
    column_notes: dict[str, str] = field(default_factory=dict)       # "table.col" -> meaning
    joins: list[JoinEvidence] = field(default_factory=list)
    values: list[ValueEvidence] = field(default_factory=list)
    findings: list[str] = field(default_factory=list)                 # sub-question results etc.
    ambiguities: list[str] = field(default_factory=list)
    resolutions: list[str] = field(default_factory=list)
    ungrounded: list[str] = field(default_factory=list)               # entities with no hit in the data
    extra_hints: list[str] = field(default_factory=list)              # glossary + disagreement evidence

    def grounded_terms(self) -> set[str]:
        return {v.term.lower() for v in self.values}

    def add_value(self, ev: ValueEvidence) -> None:
        if not any((e.term, e.table, e.column) == (ev.term, ev.table, ev.column) for e in self.values):
            self.values.append(ev)

    def add_join(self, j: JoinEvidence) -> None:
        key = {j.left.lower(), j.right.lower()}
        if not any({e.left.lower(), e.right.lower()} == key for e in self.joins):
            self.joins.append(j)

    def hints(self, max_values: int = 8, max_joins: int = 6) -> list[str]:
        out: list[str] = []
        for v in self.values[:max_values]:
            shown = ", ".join(f"'{x}'" for x in v.values[:3])
            tail = "" if v.exact else " (the spelling differs from the question; use the stored spelling)"
            out.append(f"Hint: the value '{v.term}' is stored as {shown} in {v.table}.{v.column}{tail}.")
        for t in self.ungrounded[:4]:
            out.append(f"Hint: '{t}' was not found as a value in the data; it may be a column or a concept.")
        for j in self.joins[:max_joins]:
            tail = f" (key overlap {j.overlap:.0%})" if j.overlap is not None else ""
            out.append(f"Hint: join {j.left} = {j.right}{tail}.")
        for k, m in list(self.column_notes.items())[:8]:
            out.append(f"Hint: {k} — {m}.")
        out += [f"Hint: {r}" if not r.startswith("Hint") else r for r in self.resolutions[:4]]
        out += self.findings[:3]
        out += self.extra_hints
        return out

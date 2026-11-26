"""Optional static knowledge that can't be learned from data (metrics, known joins, column docs)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .schema.linker import tokens


@dataclass
class Glossary:
    metrics: dict[str, str] = field(default_factory=dict)       # term -> definition
    joins: list[str] = field(default_factory=list)              # "orders.customer_id = customers.id"
    columns: dict[str, str] = field(default_factory=dict)       # "table.column" -> description

    @classmethod
    def load(cls, path: str | Path | None) -> "Glossary":
        if not path:
            return cls()
        data = yaml.safe_load(Path(path).read_text()) or {}
        return cls(dict(data.get("metrics") or {}), list(data.get("joins") or []),
                   dict(data.get("columns") or {}))

    def column_comments(self, table: str) -> dict[str, str]:
        pre = table.lower() + "."
        return {k[len(pre):]: v for k, v in self.columns.items() if k.lower().startswith(pre)}

    def hints(self, question: str, linked_tables: list[str]) -> list[str]:
        q = set(tokens(question))
        out = [f"Definition: {term} = {d}" for term, d in self.metrics.items() if set(tokens(term)) & q]
        low = {t.lower() for t in linked_tables}
        for j in self.joins:
            mentioned = {side.strip().split(".")[0].lower() for side in j.replace("=", " = ").split("=")
                         if "." in side}
            if mentioned and mentioned <= low:
                out.append(f"Known join: {j}")
        return out

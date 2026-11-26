"""Plain data types shared across the package (no behaviour beyond lookups)."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Column:
    name: str
    type: str = "TEXT"          # SQLite-flavoured type that Arctic sees
    native_type: str = ""       # the engine's own type string
    notnull: bool = False


@dataclass
class ForeignKey:
    columns: list[str]
    ref_table: str
    ref_columns: list[str]


@dataclass
class Table:
    name: str
    columns: list[Column]
    primary_key: list[str] = field(default_factory=list)
    foreign_keys: list[ForeignKey] = field(default_factory=list)

    def find_column(self, name: str) -> Column | None:
        low = name.lower()
        for c in self.columns:
            if c.name.lower() == low:
                return c
        return None

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]


@dataclass
class Catalog:
    tables: dict[str, Table]
    _lower: dict[str, str] = field(init=False, repr=False, default_factory=dict)

    def __post_init__(self) -> None:
        self._lower = {n.lower(): n for n in self.tables}

    def find_table(self, name: str) -> Table | None:
        real = self._lower.get(name.lower())
        return self.tables[real] if real else None

    @property
    def table_names(self) -> list[str]:
        return list(self.tables)

    def fk_neighbors(self, name: str) -> set[str]:
        """Tables connected to `name` by a foreign key in either direction."""
        out: set[str] = set()
        t = self.find_table(name)
        if t is None:
            return out
        for fk in t.foreign_keys:
            ref = self.find_table(fk.ref_table)
            if ref is not None:
                out.add(ref.name)
        for other in self.tables.values():
            for fk in other.foreign_keys:
                ref = self.find_table(fk.ref_table)
                if ref is not None and ref.name == t.name:
                    out.add(other.name)
        out.discard(t.name)
        return out

    def column_refs(self) -> list[tuple[str, str]]:
        return [(t.name, c.name) for t in self.tables.values() for c in t.columns]


# ---- failure taxonomy (used by the inner loop, the logger and the evaluator) ----
SYNTAX = "syntax"
UNSAFE = "unsafe"
UNKNOWN_TABLE = "unknown_table"
UNKNOWN_COLUMN = "unknown_column"
OUT_OF_SCOPE = "out_of_scope_table"
TIMEOUT = "timeout"
EXEC_ERROR = "exec_error"
NO_OUTPUT = "no_output"
EMPTY_RESULT = "empty_result"
WRONG_TABLE = "wrong_table"
WRONG_JOIN = "wrong_join"
WRONG_VALUE = "wrong_value"
SEMANTIC = "semantic"

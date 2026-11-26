"""Database adapter interface + the deterministic probe primitives built on top of it.

Every adapter is read-only by construction (engine-level read-only session, statement timeout,
row cap). Arctic always writes SQLite-flavoured SQL; the adapter's `dialect` tells the pipeline what to
transpile to before execution.
"""
from __future__ import annotations

import re
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from ..sql.dialect import apply_row_limit
from ..models import Catalog, EXEC_ERROR, SYNTAX, TIMEOUT, UNKNOWN_COLUMN, UNKNOWN_TABLE


class DBError(Exception):
    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind
        self.message = message


_ERR_PATTERNS = [
    (UNKNOWN_TABLE, re.compile(r"no such table|doesn't exist|relation .* does not exist|unknown table|table .* not found", re.I)),
    (UNKNOWN_COLUMN, re.compile(r"no such column|unknown column|column .* does not exist|has no column", re.I)),
    (TIMEOUT, re.compile(r"interrupt|timeout|timed out|statement timeout|max_execution_time|canceling statement", re.I)),
    (SYNTAX, re.compile(r"syntax error|near \"|you have an error in your sql syntax|incomplete input|unrecognized token", re.I)),
]


def classify_db_error(message: str) -> str:
    for kind, pat in _ERR_PATTERNS:
        if pat.search(message):
            return kind
    return EXEC_ERROR


@dataclass
class ExecResult:
    columns: list[str]
    rows: list[tuple]
    truncated: bool = False
    elapsed_s: float = 0.0

    def preview(self, max_rows: int = 5, max_cell: int = 40) -> str:
        def cell(v):
            s = "NULL" if v is None else str(v)
            return s if len(s) <= max_cell else s[: max_cell - 1] + "…"
        lines = [" | ".join(self.columns)] + [" | ".join(cell(v) for v in r) for r in self.rows[:max_rows]]
        more = len(self.rows) - max_rows
        if more > 0 or self.truncated:
            lines.append("…")
        return "\n".join(lines)


class DBAdapter(ABC):
    dialect = "sqlite"
    like_op = "LIKE"

    def __init__(self) -> None:
        self._catalog: Catalog | None = None
        self._lock = threading.RLock()

    # ---- engine specific -------------------------------------------------------------------
    @abstractmethod
    def _run(self, sql: str, params: tuple, max_rows: int | None, timeout_s: float
             ) -> tuple[list[str], list[tuple], bool]: ...

    @abstractmethod
    def _load_catalog(self) -> Catalog: ...

    @abstractmethod
    def _explain_sql(self, sql: str) -> str: ...

    def close(self) -> None:  # pragma: no cover - trivial
        pass

    def quote(self, ident: str) -> str:
        return '"' + ident.replace('"', '""') + '"'

    # ---- public API ------------------------------------------------------------------------
    def catalog(self) -> Catalog:
        if self._catalog is None:
            with self._lock:
                self._catalog = self._load_catalog()
        return self._catalog

    def execute(self, sql: str, *, params: tuple = (), limit: int | None = 10,
                timeout_s: float = 10.0) -> ExecResult:
        """Run one read-only statement. `limit=None` fetches everything (evaluation only)."""
        if limit:
            sql = apply_row_limit(sql, self.dialect, limit)
        t0 = time.monotonic()
        with self._lock:
            cols, rows, more = self._run(sql, tuple(params), limit, timeout_s)
        truncated = more or (limit is not None and len(rows) > limit)
        if limit is not None:
            rows = rows[:limit]
        return ExecResult(cols, rows, truncated, time.monotonic() - t0)

    def explain(self, sql: str, timeout_s: float = 10.0) -> None:
        with self._lock:
            self._run(self._explain_sql(sql), (), 1, timeout_s)

    # ---- deterministic probe primitives (templated, never LLM-written) ----------------------
    def count_rows(self, table: str, timeout_s: float = 2.0) -> int | None:
        try:
            return int(self.execute(f"SELECT COUNT(*) FROM {self.quote(table)}", limit=1,
                                    timeout_s=timeout_s).rows[0][0])
        except DBError:
            return None

    def sample_rows(self, table: str, n: int = 5, timeout_s: float = 3.0) -> ExecResult:
        return self.execute(f"SELECT * FROM {self.quote(table)}", limit=n, timeout_s=timeout_s)

    def distinct_values(self, table: str, column: str, n: int = 10, like: str | None = None,
                        timeout_s: float = 3.0) -> list:
        q, c = self.quote(table), self.quote(column)
        where, params = f"{c} IS NOT NULL", ()
        if like:
            where += f" AND CAST({c} AS {self._text_type}) {self.like_op} ?"
            params = (f"%{like}%",)
        res = self.execute(f"SELECT DISTINCT {c} FROM {q} WHERE {where}", params=params, limit=n,
                           timeout_s=timeout_s)
        return [r[0] for r in res.rows]

    def value_matches(self, table: str, column: str, term: str, n: int = 3,
                      timeout_s: float = 2.0) -> list:
        return self.distinct_values(table, column, n=n, like=term, timeout_s=timeout_s)

    def join_overlap(self, lt: str, lc: str, rt: str, rc: str, sample: int = 100,
                     timeout_s: float = 3.0) -> tuple[int, int]:
        """(matched, sampled): how many of up to `sample` distinct left keys exist in the right column."""
        lq, lcq, rq, rcq = self.quote(lt), self.quote(lc), self.quote(rt), self.quote(rc)
        sql = (f"SELECT COUNT(*), SUM(CASE WHEN a.k IN (SELECT {rcq} FROM {rq}) THEN 1 ELSE 0 END) "
               f"FROM (SELECT DISTINCT {lcq} AS k FROM {lq} WHERE {lcq} IS NOT NULL LIMIT {int(sample)}) a")
        row = self.execute(sql, limit=1, timeout_s=timeout_s).rows[0]
        return int(row[1] or 0), int(row[0] or 0)

    _text_type = "TEXT"

    # ---- helpers for subclasses ------------------------------------------------------------
    @staticmethod
    def map_type(native: str) -> str:
        """Map an engine type string to the SQLite-flavoured type Arctic was trained on."""
        t = (native or "").lower()
        if re.search(r"timestamp|datetime", t):
            return "DATETIME"
        if re.search(r"\bdate\b", t):
            return "DATE"
        if re.search(r"bool", t):
            return "INTEGER"
        if re.search(r"int|serial", t) and "interval" not in t:
            return "INTEGER"
        if re.search(r"real|floa|doub|numeric|decimal|money", t):
            return "REAL"
        if re.search(r"blob|bytea|binary", t):
            return "BLOB"
        return "TEXT"

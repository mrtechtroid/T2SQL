from __future__ import annotations

import sqlite3
import time

from ..models import Catalog, Column, ForeignKey, Table
from .base import DBAdapter, DBError, classify_db_error


class SQLiteAdapter(DBAdapter):
    dialect = "sqlite"

    def __init__(self, path: str, read_only: bool = True):
        super().__init__()
        self.path = str(path)
        uri = f"file:{self.path}?mode={'ro' if read_only else 'rwc'}"
        self.conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        self.conn.text_factory = lambda b: b.decode("utf-8", errors="ignore")
        if read_only:
            self.conn.execute("PRAGMA query_only = ON")

    def close(self) -> None:
        self.conn.close()

    def _run(self, sql, params, max_rows, timeout_s):
        deadline = time.monotonic() + timeout_s
        self.conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 20000)
        cur = None
        try:
            cur = self.conn.execute(sql, params)
            cols = [d[0] for d in cur.description] if cur.description else []
            rows = cur.fetchmany(max_rows + 1) if max_rows else cur.fetchall()
            return cols, [tuple(r) for r in rows], bool(max_rows) and len(rows) > max_rows
        except sqlite3.Error as e:
            raise DBError(classify_db_error(str(e)), str(e)) from e
        finally:
            self.conn.set_progress_handler(None, 0)
            if cur is not None:
                cur.close()

    def _explain_sql(self, sql: str) -> str:
        return f"EXPLAIN QUERY PLAN {sql}"

    def _load_catalog(self) -> Catalog:
        q = self.quote
        names = [r[0] for r in self.conn.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table','view') AND name NOT LIKE 'sqlite_%' "
            "ORDER BY name")]
        tables: dict[str, Table] = {}
        for name in names:
            info = self.conn.execute(f"PRAGMA table_info({q(name)})").fetchall()
            cols = [Column(r[1], (r[2] or "TEXT").upper() or "TEXT", r[2] or "", bool(r[3])) for r in info]
            pk = [r[1] for r in sorted((r for r in info if r[5]), key=lambda r: r[5])]
            tables[name] = Table(name, cols, pk, [])
        for name in names:
            groups: dict[int, list] = {}
            for r in self.conn.execute(f"PRAGMA foreign_key_list({q(name)})"):
                groups.setdefault(r[0], []).append(r)
            for rows in groups.values():
                rows.sort(key=lambda r: r[1])
                ref = rows[0][2]
                ref_cols = [r[4] for r in rows]
                if any(c is None for c in ref_cols):
                    ref_cols = tables[ref].primary_key if ref in tables else []
                tables[name].foreign_keys.append(ForeignKey([r[3] for r in rows], ref, list(ref_cols)))
        return Catalog(tables)

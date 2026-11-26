from __future__ import annotations

from ..config import DBConfig
from ..sql.dialect import norm_dialect
from .base import DBAdapter


def open_adapter(cfg: DBConfig) -> DBAdapter:
    engine = norm_dialect(cfg.engine)
    if engine == "sqlite":
        from .sqlite import SQLiteAdapter
        if not cfg.path:
            raise ValueError("db.path is required for sqlite")
        return SQLiteAdapter(cfg.path)
    if engine == "postgres":
        from .postgres import PostgresAdapter
        return PostgresAdapter(cfg)
    from .mysql import MySQLAdapter
    return MySQLAdapter(cfg)

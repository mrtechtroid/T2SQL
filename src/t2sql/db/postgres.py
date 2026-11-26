from __future__ import annotations

from ..config import DBConfig
from ..models import Catalog, Column, ForeignKey, Table
from .base import DBAdapter, DBError, classify_db_error


def _fmt_params(sql: str, params: tuple) -> str:
    """Probe templates use `?`; psycopg wants %s (and literal % doubled) when params are present."""
    return sql.replace("%", "%%").replace("?", "%s") if params else sql


class PostgresAdapter(DBAdapter):
    dialect = "postgres"
    like_op = "ILIKE"

    def __init__(self, cfg: DBConfig):
        super().__init__()
        try:
            import psycopg
        except ImportError as e:  # pragma: no cover
            raise ImportError("PostgreSQL support needs: pip install 't2sql[postgres]'") from e
        self.schema = cfg.schema or "public"
        kw = dict(autocommit=True, options="-c default_transaction_read_only=on")
        if cfg.dsn:
            self.conn = psycopg.connect(cfg.dsn, **kw)
        else:
            self.conn = psycopg.connect(host=cfg.host, port=cfg.port or 5432, user=cfg.user,
                                        password=cfg.password, dbname=cfg.database, **kw)
        self._psycopg = psycopg
        with self.conn.cursor() as cur:
            cur.execute("SELECT set_config('search_path', %s, false)", (self.schema,))

    def close(self) -> None:
        self.conn.close()

    def _run(self, sql, params, max_rows, timeout_s):
        try:
            with self.conn.cursor() as cur:
                cur.execute(f"SET statement_timeout = {int(timeout_s * 1000)}")
                cur.execute(_fmt_params(sql, params), params or None)
                cols = [d.name for d in cur.description] if cur.description else []
                rows = cur.fetchmany(max_rows + 1) if max_rows else cur.fetchall()
                return cols, [tuple(r) for r in rows], bool(max_rows) and len(rows) > max_rows
        except self._psycopg.Error as e:
            raise DBError(classify_db_error(str(e)), str(e).strip()) from e

    def _explain_sql(self, sql: str) -> str:
        return f"EXPLAIN {sql}"

    def _load_catalog(self) -> Catalog:
        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT table_name, column_name, data_type, is_nullable FROM information_schema.columns "
                "WHERE table_schema = %s ORDER BY table_name, ordinal_position", (self.schema,))
            tables: dict[str, Table] = {}
            for t, c, dt, nullable in cur.fetchall():
                tables.setdefault(t, Table(t, [])).columns.append(
                    Column(c, self.map_type(dt), dt, nullable == "NO"))
            cur.execute(_CON_SQL, (self.schema, "p"))
            for tbl, cols, _rt, _rc in cur.fetchall():
                if tbl in tables:
                    tables[tbl].primary_key = list(cols)
            cur.execute(_CON_SQL, (self.schema, "f"))
            for tbl, cols, rt, rc in cur.fetchall():
                if tbl in tables:
                    tables[tbl].foreign_keys.append(ForeignKey(list(cols), rt, list(rc or [])))
        return Catalog(tables)


_CON_SQL = """
SELECT cl.relname,
       ARRAY(SELECT a.attname FROM pg_attribute a WHERE a.attrelid = con.conrelid
             AND a.attnum = ANY(con.conkey) ORDER BY array_position(con.conkey, a.attnum)),
       fcl.relname,
       ARRAY(SELECT a.attname FROM pg_attribute a WHERE a.attrelid = con.confrelid
             AND a.attnum = ANY(con.confkey) ORDER BY array_position(con.confkey, a.attnum))
FROM pg_constraint con
JOIN pg_class cl ON cl.oid = con.conrelid
JOIN pg_namespace n ON n.oid = cl.relnamespace
LEFT JOIN pg_class fcl ON fcl.oid = con.confrelid
WHERE n.nspname = %s AND con.contype = %s
"""

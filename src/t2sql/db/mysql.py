from __future__ import annotations

from ..config import DBConfig
from ..models import Catalog, Column, ForeignKey, Table
from .base import DBAdapter, DBError, classify_db_error


def _fmt_params(sql: str, params: tuple) -> str:
    return sql.replace("%", "%%").replace("?", "%s") if params else sql


class MySQLAdapter(DBAdapter):
    dialect = "mysql"
    _text_type = "CHAR"

    def quote(self, ident: str) -> str:
        return "`" + ident.replace("`", "``") + "`"

    def __init__(self, cfg: DBConfig):
        super().__init__()
        try:
            import pymysql
        except ImportError as e:  # pragma: no cover
            raise ImportError("MySQL support needs: pip install 't2sql[mysql]'") from e
        self._pymysql = pymysql
        self.conn = pymysql.connect(host=cfg.host, port=cfg.port or 3306, user=cfg.user,
                                    password=cfg.password, database=cfg.database, autocommit=True,
                                    read_timeout=60, charset="utf8mb4")
        self.database = cfg.database
        with self.conn.cursor() as cur:
            cur.execute("SET SESSION TRANSACTION READ ONLY")

    def close(self) -> None:
        self.conn.close()

    def _run(self, sql, params, max_rows, timeout_s):
        try:
            with self.conn.cursor() as cur:
                cur.execute(f"SET SESSION MAX_EXECUTION_TIME = {int(timeout_s * 1000)}")
                cur.execute(_fmt_params(sql, params), params or None)
                cols = [d[0] for d in cur.description] if cur.description else []
                rows = cur.fetchmany(max_rows + 1) if max_rows else cur.fetchall()
                return cols, [tuple(r) for r in rows], bool(max_rows) and len(rows) > max_rows
        except self._pymysql.MySQLError as e:
            raise DBError(classify_db_error(str(e)), str(e)) from e

    def _explain_sql(self, sql: str) -> str:
        return f"EXPLAIN {sql}"

    def _load_catalog(self) -> Catalog:
        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT table_name, column_name, data_type, is_nullable, column_key FROM "
                "information_schema.columns WHERE table_schema = DATABASE() "
                "ORDER BY table_name, ordinal_position")
            tables: dict[str, Table] = {}
            for t, c, dt, nullable, key in cur.fetchall():
                tb = tables.setdefault(t, Table(t, []))
                tb.columns.append(Column(c, self.map_type(dt), dt, nullable == "NO"))
                if key == "PRI":
                    tb.primary_key.append(c)
            cur.execute(
                "SELECT table_name, constraint_name, column_name, referenced_table_name, "
                "referenced_column_name FROM information_schema.key_column_usage "
                "WHERE table_schema = DATABASE() AND referenced_table_name IS NOT NULL "
                "ORDER BY table_name, constraint_name, ordinal_position")
            groups: dict[tuple, list] = {}
            for t, cn, c, rt, rc in cur.fetchall():
                groups.setdefault((t, cn, rt), []).append((c, rc))
            for (t, _cn, rt), pairs in groups.items():
                if t in tables:
                    tables[t].foreign_keys.append(ForeignKey([p[0] for p in pairs], rt, [p[1] for p in pairs]))
        return Catalog(tables)

import pytest

from t2sql.config import Config, Features, load_config
from t2sql.db.base import DBAdapter, DBError
from t2sql.llm import arctic
from t2sql.models import Catalog, Column, Table
from t2sql.schema.compress import compress_catalog, shard_groups
from t2sql.schema.linker import lexical_link, question_entities, search_columns
from t2sql.schema.render import render_create_table
from t2sql.sql.dialect import (SqlSyntaxError, UnsafeSQL, apply_row_limit, ensure_safe_select,
                               parse_statement, to_dialect)
from t2sql.sql.schema_check import check_and_canonicalize


def test_arctic_prompt_layout():
    m = arctic.build_messages("CREATE TABLE t (a INTEGER);", "How many?", ["Hint: x"], "ev")
    assert m[0]["role"] == "system" and m[0]["content"].startswith("You are a data science expert.")
    u = m[1]["content"]
    assert u.startswith("Database Engine:\nSQLite\n\nDatabase Schema:\n```sql\nCREATE TABLE t")
    assert "Question:\nev\nHint: x\nHow many?\n\nInstructions:" in u
    assert u.rstrip().endswith("```")


@pytest.mark.parametrize("text,expected", [
    ("<think>a</think>\n<answer>\n```sql\nSELECT 1;\n```\n</answer>", "SELECT 1"),
    ("```sql\nselect 2\n```", "select 2"),
    ("<think>cut off", None),
    ("```sql\n-- Your SQL query\n```", None),
])
def test_parse_output(text, expected):
    assert arctic.parse_output(text) == expected


def test_safety():
    for bad in ["DROP TABLE x", "select 1; select 2", "select pg_sleep(1)", "UPDATE t SET a=1",
                "select * into x from y", "PRAGMA table_info(t)"]:
        with pytest.raises((UnsafeSQL, SqlSyntaxError)):
            ensure_safe_select(parse_statement(bad, "sqlite"))
    ensure_safe_select(parse_statement("WITH a AS (SELECT 1 x) SELECT * FROM a UNION SELECT 2", "sqlite"))


def test_row_limit_and_transpile():
    assert apply_row_limit("SELECT * FROM t", "sqlite", 10).endswith("LIMIT 11")
    assert apply_row_limit("SELECT * FROM t LIMIT 3", "sqlite", 10) == "SELECT * FROM t LIMIT 3"
    assert "LIMIT 5 OFFSET 2" in to_dialect("SELECT a FROM t LIMIT 2, 5", "sqlite", "postgres")
    assert "COALESCE" in to_dialect("SELECT IFNULL(a,0) FROM t", "sqlite", "postgres")
    assert "`my t`" in to_dialect('SELECT 1 FROM "my t"', "sqlite", "mysql")


def test_type_mapping():
    m = DBAdapter.map_type
    assert [m(x) for x in ["bigint", "character varying", "numeric(10,2)", "timestamp without time zone",
                           "date", "boolean", "bytea", "jsonb", "interval"]] == \
        ["INTEGER", "TEXT", "REAL", "DATETIME", "DATE", "INTEGER", "BLOB", "TEXT", "TEXT"]


def test_schema_check_and_canonicalize(adapter):
    cat = adapter.catalog()
    r = check_and_canonicalize(parse_statement(
        'select C.NAME, sum(o.TOTAL_AMOUNT) from Orders o join CUSTOMERS c on c.id=o.customer_id '
        'where c.state = "SC" group by 1', "sqlite"), cat, None)
    assert not r.issues
    assert "'SC'" in r.expr.sql("sqlite")                     # double-quoted unknown id -> string literal
    assert ("customers", "name") in r.columns
    r = check_and_canonicalize(parse_statement("select custmer_id, nme from orders", "sqlite"), cat)
    assert {i.kind for i in r.issues} == {"unknown_column"}
    assert "customer_id" in r.issues[0].suggestions
    r = check_and_canonicalize(parse_statement("select * from custmers", "sqlite"), cat)
    assert r.issues[0].kind == "unknown_table" and "customers" in r.issues[0].suggestions
    r = check_and_canonicalize(parse_statement("select * from products", "sqlite"), cat, {"orders"})
    assert r.issues[0].kind == "out_of_scope_table"
    # CTE / derived aliases are not false positives
    r = check_and_canonicalize(parse_statement(
        "with t as (select customer_id c, sum(total_amount) s from orders group by 1) select c, s from t order by s", "sqlite"), cat)
    assert not r.issues


def test_catalog_and_linker(adapter):
    cat = adapter.catalog()
    assert cat.tables["orders"].foreign_keys[0].ref_table == "customers"
    assert cat.fk_neighbors("orders") == {"customers", "order_items"}
    assert lexical_link("total amount of orders per customer", cat)[0] in ("orders", "customers")
    assert ("orders", "total_amount") in [(t, c) for t, c, _ in search_columns(cat, ["total", "amount"])]
    assert question_entities("Orders from 'CHARLESTON' by Ann Lee")[0]["text"] == "CHARLESTON"


def test_shard_grouping_and_render():
    cols = [Column("id", "INTEGER"), Column("ts", "DATETIME")]
    cat = Catalog({f"events_2024010{i}": Table(f"events_2024010{i}", list(cols)) for i in range(1, 5)}
                  | {"users": Table("users", [Column("id", "INTEGER")], ["id"])})
    assert list(shard_groups(cat)) == ["events"]
    text, _ = compress_catalog(cat)
    assert "events_* [4 sharded tables" in text and "users(id int pk)" in text
    sql = render_create_table(Table("t", [Column("a", "TEXT"), Column("b", "INTEGER")], ["a"]), {"a": ["x'y"]})
    assert sql == "CREATE TABLE t (\n    a TEXT, -- example: ['x''y']\n    b INTEGER,\n    PRIMARY KEY (a)\n);"


def test_adapter_readonly_timeout_and_errors(adapter):
    with pytest.raises(DBError) as e:
        adapter.execute("INSERT INTO orders VALUES (99,1,1,'x','2024-01-01')")
    assert e.value.kind == "exec_error"
    with pytest.raises(DBError) as e:
        adapter.execute("select nope from orders")
    assert e.value.kind == "unknown_column"
    with pytest.raises(DBError) as e:
        adapter.execute("with recursive r(x) as (select 1 union all select x+1 from r) select count(*) from r",
                        timeout_s=0.3)
    assert e.value.kind == "timeout"
    assert len(adapter.execute("select * from order_items", limit=2).rows) == 2
    assert adapter.execute("select * from order_items", limit=2).truncated
    assert adapter.join_overlap("orders", "customer_id", "customers", "id") == (4, 4)


def test_config_loading(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("features: v1\nbudgets: {n_candidates: 4, row_limit: 10}\ndb: {engine: postgres, dsn: 'x'}\n")
    c = load_config(p, {"budgets": {"max_repair_rounds": 1}})
    assert c.budgets.n_candidates == 4 and c.budgets.max_repair_rounds == 1 and c.budgets.learn_max_seconds == 30
    assert c.features.orient and not c.features.learn and c.db.engine == "postgres"
    assert c.orchestrator.extra_body["chat_template_kwargs"]["enable_thinking"] is False
    with pytest.raises(ValueError):
        load_config(None, {"budgets": {"bogus": 1}})
    assert Features.preset("v0").repair and not Features.preset("v0").orient

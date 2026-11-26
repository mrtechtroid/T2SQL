import json
import sqlite3

import httpx
import pytest

from t2sql.cli import main
from t2sql.config import Features
from t2sql.eval.datasets import BenchSpec, load_benchmark
from t2sql.eval.metrics import classify_failure, execution_match, gold_schema_usage, linker_recall
from t2sql.eval.runner import ablate, ablation_configs, evaluate
from t2sql.llm.client import OpenAICompatClient, extract_json
from t2sql.llm.fake import FakeChat, arctic_answer
from t2sql.pipeline import Pipeline

from test_pipeline import GOOD


@pytest.fixture()
def bench(tmp_path, db_path):
    root = tmp_path / "dbs" / "shop"
    root.mkdir(parents=True)
    (root / "shop.sqlite").write_bytes(open(db_path, "rb").read())
    data = [
        {"question_id": 1, "db_id": "shop", "question": "Total paid amount in Charleston?", "SQL": GOOD, "difficulty": "simple"},
        {"question_id": 2, "db_id": "shop", "question": "How many orders?", "SQL": "SELECT COUNT(*) FROM orders", "difficulty": "simple"},
        {"question_id": 3, "db_id": "shop", "question": "Names of customers in CO", "SQL": "SELECT name FROM customers WHERE state='CO'", "difficulty": "moderate"},
        {"question_id": 4, "db_id": "shop", "question": "Count products", "SQL": "SELECT COUNT(*) FROM products", "difficulty": "simple"},
    ]
    f = tmp_path / "dev.json"
    f.write_text(json.dumps(data))
    return BenchSpec("mini", str(f), str(tmp_path / "dbs"))


def arctic_by_question():
    answers = {
        "Total paid amount in Charleston?": GOOD,
        "How many orders?": "SELECT COUNT(*) FROM orders",
        "Names of customers in CO": "SELECT name FROM customers WHERE state='MA'",     # wrong value
        "Count products": "SELECT COUNT(*) FROM order_items",                          # wrong table
    }

    def h(messages, **kw):
        u = messages[-1]["content"]
        for q, sql in answers.items():
            if f"\n{q}\n" in u:
                return arctic_answer(sql)
        raise AssertionError(u[-300:])
    return FakeChat(h)


def test_metrics(adapter):
    cat = adapter.catalog()
    assert execution_match([(1, 2.0)], [(1, 2)]) and not execution_match([(1,)], [(2,)])
    assert execution_match([(2,), (1,)], [(1,), (2,)]) and not execution_match([(2,), (1,)], [(1,), (2,)], True)
    t, c = gold_schema_usage(GOOD, cat)
    assert t == {"orders", "customers"} and ("orders", "status") in c
    assert linker_recall(t, c, ["orders"]) == (0.5, pytest.approx(3 / 5))
    assert linker_recall(t, c, ["orders", "customers"], {"orders": ["id"]})[1] < 1.0
    g = "SELECT name FROM customers WHERE state='CO'"
    assert classify_failure("SELECT name FROM customers WHERE state='MA'", g, cat, None) == "wrong_value"
    assert classify_failure("SELECT name FROM products", g, cat, None) == "wrong_table"
    assert classify_failure("SELECT c.name FROM customers c", GOOD, cat, None) == "wrong_table"
    assert classify_failure("SELECT c.name FROM customers c JOIN orders o ON o.id=c.id", GOOD, cat, None) == "wrong_join"
    assert classify_failure("SELECT nope FROM customers", g, cat, None) == "unknown_identifier"
    assert classify_failure(None, g, cat, None) == "no_output"


def test_evaluate_end_to_end(bench, cfg, tmp_path):
    cfg.features = Features.preset("v0")
    rep = evaluate(bench, cfg, workers=2, out_dir=tmp_path / "runs", progress=False,
                   pipeline_factory=lambda c: Pipeline(c, arctic_by_question(), False))
    s = rep.summary
    assert s["n"] == 4 and s["ex"] == 50.0
    assert s["failures"] == {"wrong_value": 1, "wrong_table": 1}
    assert s["table_recall"] == 100.0 and s["by_difficulty"]["simple"]["n"] == 3
    assert (tmp_path / "runs" / "mini" / "report.md").exists()
    assert len((tmp_path / "runs" / "mini" / "predictions.jsonl").read_text().splitlines()) == 4


def test_ablation_configs_follow_document_order(cfg):
    m = ablation_configs(cfg, "minus")
    assert list(m) == ["full", "minus_exploration", "minus_sampling_voting", "minus_repair"]
    assert not m["minus_exploration"].features.learn and m["minus_exploration"].features.sampling
    assert not m["minus_sampling_voting"].features.sampling and m["minus_repair"].features.learn
    assert not m["minus_repair"].features.repair and m["full"].budgets.n_candidates == 5
    lad = ablation_configs(cfg, "ladder")
    assert [k for k in lad] == ["v0", "v1", "v2", "v3"] and not lad["v1"].features.learn


def test_ablate_runs(bench, cfg, tmp_path):
    reps = ablate(bench, cfg, "ladder", workers=2, out_dir=tmp_path / "r", progress=False,
                  pipeline_factory=lambda c: Pipeline(c, arctic_by_question(), False))
    assert set(reps) == {"v0", "v1", "v2", "v3"}


def test_load_benchmark_missing_db(tmp_path):
    f = tmp_path / "d.json"
    f.write_text(json.dumps([{"db_id": "nope", "question": "q", "SQL": "select 1"}]))
    with pytest.raises(FileNotFoundError):
        load_benchmark(BenchSpec("x", str(f), str(tmp_path)))


def test_cli_ask(db_path, capsys, monkeypatch):
    import t2sql.pipeline as P
    orig = P.Pipeline

    class Fake(orig):
        def __init__(self, cfg, arctic_client=None, orch_client=None, **kw):
            super().__init__(cfg, FakeChat(lambda m, **k: arctic_answer(GOOD)), False)
    monkeypatch.setattr(P, "Pipeline", Fake)
    assert main(["ask", "--db", db_path, "--features", "v0", "--no-orchestrator", "total?"]) == 0
    out = capsys.readouterr().out
    assert "170.0" in out and "confidence" in out
    assert main(["schema", "--db", db_path]) == 0


def test_api(db_path, cfg):
    from fastapi.testclient import TestClient
    from t2sql.api import create_app
    cfg.db.path = db_path
    cfg.features = Features.preset("v0")
    app = create_app(cfg, Pipeline(cfg, FakeChat(lambda m, **k: arctic_answer(GOOD)), False))
    c = TestClient(app)
    assert c.get("/health").json()["status"] == "ok"
    assert "customers(" in c.get("/schema").json()["catalog"]
    r = c.post("/ask", json={"question": "total?"}).json()
    assert r["ok"] and r["rows"] == [[170.0]]
    assert c.post("/ask", json={"question": "  "}).status_code == 422


def test_http_client_parses_tool_calls_and_retries():
    calls = {"n": 0}

    def handler(request: httpx.Request):
        calls["n"] += 1
        body = json.loads(request.content)
        assert body["model"] == "orchestrator" and body["chat_template_kwargs"]["enable_thinking"] is False
        if calls["n"] == 1:
            return httpx.Response(503, text="busy")
        return httpx.Response(200, json={"choices": [{"message": {"content": None, "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "find_value", "arguments": "{\"value\": \"x\"}"}}]},
            "finish_reason": "tool_calls"}], "usage": {"completion_tokens": 5}})
    from t2sql.config import Config
    c = OpenAICompatClient(Config().orchestrator, httpx.Client(transport=httpx.MockTransport(handler)))
    r = c.chat([{"role": "user", "content": "hi"}], tools=[{"type": "function", "function": {"name": "find_value"}}])
    assert r.choices[0].tool_calls[0].arguments == {"value": "x"} and calls["n"] == 2


def test_extract_json_variants():
    assert extract_json('Sure!\n```json\n{"a": [1, {"b": 2}]}\n```') == {"a": [1, {"b": 2}]}
    assert extract_json("no json") is None

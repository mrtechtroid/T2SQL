import json

import pytest

from t2sql.config import Features
from t2sql.context import Deadline
from t2sql.llm.client import LLMError
from t2sql.llm.fake import FakeChat, arctic_answer, scripted, text_response, tool_response
from t2sql.pipeline import Pipeline

Q_REV = "What is the total amount of paid orders for customers in Charleston?"
GOOD = ("SELECT SUM(o.total_amount) FROM orders o JOIN customers c ON c.id = o.customer_id "
        "WHERE c.city = 'CHARLESTON' AND o.status = 'paid'")


def orient_json(tables, entities=(), ambiguities=()):
    return json.dumps({"candidate_tables": list(tables), "entities": [{"text": t, "kind": k} for t, k in entities],
                       "ambiguities": list(ambiguities)})


def orch_router(orient=None, tools=None, judge=None):
    """Route orchestrator calls: orient JSON, tool-loop (scripted list of ChatResponses), judge JSON."""
    tools = list(tools or [])

    def handler(messages, **kw):
        sys = messages[0]["content"]
        if "planning component" in sys:
            return orient or orient_json([])
        if "judge SQL" in sys:
            return judge or json.dumps({"choice": 0, "reason": "x"})
        return tools.pop(0) if len(tools) > 1 else tools[0]
    return FakeChat(handler)


def run(cfg, adapter, arctic, orch, q=Q_REV, ev=""):
    return Pipeline(cfg, arctic, False if orch is None else orch).run(q, ev, adapter=adapter)


def test_v0_generate_and_inner_loop(cfg, adapter):
    cfg.features = Features.preset("v0")
    a = scripted(arctic_answer(GOOD))
    r = run(cfg, adapter, a, None)
    assert r.ok and r.rows == [[170.0]] and r.stats["arctic_calls"] == 1
    assert set(r.linked_tables) >= {"orders", "customers"}      # small schema -> full schema
    # native prompt: schema carries sample values
    assert "example: ['CHARLESTON', 'Boston']" in a.last_user()


def test_repair_on_unknown_column_only_on_failure(cfg, adapter):
    cfg.features = Features.preset("v0")
    bad = GOOD.replace("total_amount", "totl_amount")

    def h(messages, **kw):
        u = messages[-1]["content"]
        return arctic_answer(GOOD if "A previous attempt failed" in u else bad)
    a = FakeChat(h)
    r = run(cfg, adapter, a, None)
    assert r.ok and r.rows == [[170.0]] and a.calls == 2
    prompt = a.log[-1]["messages"][-1]["content"]
    assert "no such column: o.totl_amount" in prompt and "total_amount" in prompt   # error + nearest names
    assert r.failures and r.failures[0]["kind"] == "unknown_column"
    # passing query => exactly one call, no repair
    a2 = scripted(arctic_answer(GOOD))
    assert run(cfg, adapter, a2, None).stats["repairs"] == 0 and a2.calls == 1


def test_unsafe_sql_rejected_then_repaired(cfg, adapter):
    cfg.features = Features.preset("v0")
    a = scripted(arctic_answer("DROP TABLE orders"), arctic_answer(GOOD))
    r = run(cfg, adapter, a, None)
    assert r.ok and r.failures[0]["kind"] == "unsafe"
    assert adapter.count_rows("orders") == 5


def test_retry_cap(cfg, adapter):
    cfg.features = Features.preset("v0")
    a = scripted(arctic_answer("SELECT nope FROM orders"))
    r = run(cfg, adapter, a, None)
    assert not r.ok and a.calls == 1 + cfg.budgets.max_repair_rounds and r.error


def test_widening_out_of_scope_table(cfg, adapter):
    cfg.features = Features.preset("v1")
    cfg.budgets.max_tables_in_prompt = 2          # forces a non-trivial linked set
    orch = orch_router(orient=orient_json(["orders"]))

    def h(messages, **kw):
        u = messages[-1]["content"]
        if "CREATE TABLE customers" in u:
            return arctic_answer(GOOD)
        return arctic_answer(GOOD)
    a = FakeChat(h)
    r = run(cfg, adapter, a, orch, q="Give me the grand sum for the shop")
    assert r.ok and "customers" in r.linked_tables
    assert a.calls == 2                            # first attempt out of scope -> widened -> repaired


def test_value_grounding_hint_reaches_arctic(cfg, adapter):
    cfg.features = Features.preset("v2")
    sql_wrong = GOOD.replace("'CHARLESTON'", "'Charleston'")

    def h(messages, **kw):
        u = messages[-1]["content"]
        return arctic_answer(GOOD if "stored as 'CHARLESTON' in customers.city" in u else sql_wrong)
    a = FakeChat(h)
    orch = orch_router(orient=orient_json(["orders", "customers"], [("Charleston", "value")]))
    r = run(cfg, adapter, a, orch)
    assert r.ok and r.rows == [[170.0]] and r.confidence in ("high", "medium")
    assert any("'Charleston'" in x or "CHARLESTON" in x for x in r.assumptions)
    assert a.calls == 1


def test_empty_result_triggers_evidence_and_regeneration(cfg, adapter):
    cfg.features = Features.preset("v3")
    cfg.features.value_probe = False              # isolate the disagreement path
    cfg.features.learn = False
    wrong = GOOD.replace("'CHARLESTON'", "'Charleston'")

    def h(messages, **kw):
        u = messages[-1]["content"]
        return arctic_answer(GOOD if "is stored as 'CHARLESTON'" in u else wrong)
    r = run(cfg, adapter, FakeChat(h), orch_router(orient=orient_json(["orders", "customers"])))
    assert r.ok and r.rows == [[170.0]] and not r.flags


def test_majority_vote_clusters_by_result(cfg, adapter):
    cfg.features = Features.preset("v3")
    cfg.features.disagreement = False
    cfg.features.learn = False
    cfg.budgets.n_candidates = 3
    other = "SELECT SUM(total_amount) FROM orders"
    a = FakeChat(lambda m, **kw: [arctic_answer(GOOD), arctic_answer(other),
                                  arctic_answer(GOOD.replace("c.id = o.customer_id", "o.customer_id = c.id"))])
    r = run(cfg, adapter, a, orch_router(orient=orient_json(["orders", "customers"])))
    assert r.ok and r.rows == [[170.0]] and r.agreement == pytest.approx(2 / 3, abs=1e-3)
    assert "candidates_disagree" in r.flags and r.confidence != "high"
    assert a.log[0]["n"] == 3 and a.log[0]["temperature"] == cfg.budgets.sample_temperature


def test_tie_goes_to_judge_then_fallback(cfg, adapter):
    cfg.features = Features.preset("v3")
    cfg.features.disagreement = False
    cfg.features.learn = False
    cfg.budgets.n_candidates = 2
    good, other = GOOD, "SELECT SUM(total_amount) FROM orders"
    a = FakeChat(lambda m, **kw: [arctic_answer(other), arctic_answer(good)])
    o = orch_router(orient=orient_json(["orders", "customers"]), judge=json.dumps({"choice": 1, "reason": "filters"}))
    r = run(cfg, adapter, a, o)
    assert r.rows == [[170.0]] and any("judge" in s for s in r.assumptions)
    a = FakeChat(lambda m, **kw: [arctic_answer(other), arctic_answer(good)])
    r = run(cfg, adapter, a, None)                 # no orchestrator: deterministic fallback, still answers
    assert r.ok and any("candidate order" in s for s in r.assumptions)


def test_tool_loop_native_calls_and_notes(cfg, adapter):
    cfg.features = Features.preset("v3")
    cfg.features.disagreement = False
    tools = [tool_response("find_value", {"value": "Denvr"}),
             tool_response("search_columns", {"keywords": ["amount"]}),
             tool_response("finish", {"linked_tables": ["orders", "customers"],
                                      "column_notes": ["orders.total_amount: order total"],
                                      "resolutions": ["revenue means orders.total_amount"]})]
    orch = orch_router(orient=orient_json(["orders"], [("Denvr", "value")], ["revenue"]), tools=tools)
    a = scripted(arctic_answer(GOOD))
    r = run(cfg, adapter, a, orch, q="Revenue from Denvr?")
    names = [t["name"] for t in r.trace if t["stage"] == "tool"]
    assert names == ["find_value", "search_columns", "finish"]
    prompt = a.last_user()
    assert "orders.total_amount — order total" in prompt and "revenue means" in prompt
    assert r.stats["tool_calls"] >= 2


def test_ask_sql_subquestion_goes_through_inner_loop(cfg, adapter):
    cfg.features = Features.preset("v3")
    cfg.features.disagreement = False
    tools = [tool_response("ask_sql", {"question": "how many customers per state", "tables": ["customers"]}),
             tool_response("finish", {"linked_tables": ["orders", "customers"]})]
    orch = orch_router(orient=orient_json(["orders", "customers"], [("Zzz", "value")]), tools=tools)

    def h(messages, **kw):
        u = messages[-1]["content"]
        if "how many customers per state" in u:
            return arctic_answer("SELECT state, COUNT(*) FROM customers GROUP BY state")
        return arctic_answer(GOOD)
    a = FakeChat(h)
    r = run(cfg, adapter, a, orch)
    assert r.ok
    sub = [t for t in r.trace if t["stage"] == "tool" and t["name"] == "ask_sql"][0]
    assert sub["ok"] and "SC | 2" in sub["out"]
    # sub-question schema is limited to the requested tables
    sub_prompt = [l for l in a.log if "how many customers per state" in l["messages"][-1]["content"]][0]
    assert "CREATE TABLE orders" not in sub_prompt["messages"][-1]["content"]


def test_orchestrator_garbage_falls_back_to_deterministic(cfg, adapter):
    cfg.features = Features.preset("v3")
    orch = orch_router(orient="not json at all", tools=[text_response("I think we should look around")])
    r = run(cfg, adapter, scripted(arctic_answer(GOOD)), orch, q="Total for 'CHARLESTON' please")
    assert r.ok and r.rows == [[170.0]]


def test_orchestrator_down_still_answers(cfg, adapter):
    def boom(messages, **kw):
        raise LLMError("connection refused")
    r = run(cfg, adapter, scripted(arctic_answer(GOOD)), FakeChat(boom))
    assert r.ok and r.stats["orch_calls"] == 0


def test_arctic_down_is_reported_not_raised(cfg, adapter):
    def boom(messages, **kw):
        raise LLMError("connection refused")
    r = run(cfg, adapter, FakeChat(boom), None)
    assert not r.ok and "endpoint error" in r.error


def test_learn_time_budget_respected(cfg, adapter):
    cfg.features = Features.preset("v3")
    t = {"now": 0.0}

    def clock():
        return t["now"]

    def slow_tools(messages, **kw):
        t["now"] += 40.0                           # every orchestrator turn burns the whole budget
        return tool_response("describe_table", {"table": "orders"})
    orch = FakeChat(lambda m, **kw: orient_json(["orders", "customers"], [("Zzz", "value")])
                    if "planning component" in m[0]["content"] else slow_tools(m, **kw))
    p = Pipeline(cfg, scripted(arctic_answer(GOOD)), orch, clock=clock)
    r = p.run("Anything about Zzz?", adapter=adapter)
    learn = [x for x in r.trace if x["stage"] == "learn"][0]
    assert learn["stop"] in ("time_budget", "tool_budget") and r.stats["tool_calls"] <= 13 and r.ok


def test_tool_call_budget(cfg, adapter):
    cfg.budgets.learn_max_tool_calls = 3
    orch = orch_router(orient=orient_json(["orders"], [("Zzz", "value")]),
                       tools=[tool_response("describe_table", {"table": "orders"})])
    r = run(cfg, adapter, scripted(arctic_answer(GOOD)), orch)
    loop_calls = [t for t in r.trace if t["stage"] == "tool"]
    assert len(loop_calls) == 3


def test_json_protocol_fallback_when_native_tools_rejected(cfg, adapter):
    state = {"n": 0}

    def h(messages, **kw):
        if "planning component" in messages[0]["content"]:
            return orient_json(["orders"], [("Zzz", "value")])
        if kw.get("tools"):
            raise LLMError("bad request 400: tools unsupported")
        state["n"] += 1
        return json.dumps({"tool": "finish", "arguments": {"linked_tables": ["orders", "customers"]}}) \
            if state["n"] > 1 else json.dumps({"tool": "describe_table", "arguments": {"table": "orders"}})
    r = run(cfg, adapter, scripted(arctic_answer(GOOD)), FakeChat(h))
    assert [t["name"] for t in r.trace if t["stage"] == "tool"] == ["describe_table", "finish"]


def test_result_is_json_serialisable_and_row_capped(cfg, adapter):
    cfg.features = Features.preset("v0")
    r = run(cfg, adapter, scripted(arctic_answer("SELECT * FROM order_items")), None)
    d = json.loads(json.dumps(r.to_dict(), default=str))
    assert len(d["rows"]) == cfg.budgets.row_limit if len(d["rows"]) > 6 else True
    assert d["ok"] and "latency_s" in d["stats"]


def test_target_dialect_transpile_path(cfg, db_path):
    """Arctic writes SQLite; the pipeline must execute the transpiled SQL on the target engine."""
    from t2sql.db.sqlite import SQLiteAdapter

    class PgLike(SQLiteAdapter):                 # SQLite standing in for an engine that reports dialect=postgres
        dialect = "postgres"
    ad = PgLike(db_path)
    cfg.features = Features.preset("v0")
    sql = "SELECT IFNULL(SUM(total_amount), 0) AS s FROM Orders WHERE status = \"paid\" LIMIT 1, 1"
    r = Pipeline(cfg, scripted(arctic_answer(sql)), False).run("q", adapter=ad)
    assert r.ok, r.error
    assert "COALESCE" in r.target_sql and "OFFSET" in r.target_sql
    assert "'paid'" in r.target_sql                       # "paid" became a literal (SQLite semantics)
    ad.close()

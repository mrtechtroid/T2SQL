#!/usr/bin/env python3
"""Smoke-test both served models: reachability, Arctic output format, orchestrator tool calling + JSON mode.
    python scripts/check_endpoints.py [--arctic http://localhost:8001/v1] [--orch http://localhost:8002/v1]
"""
import argparse
import json
import sys
import time

import httpx

sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__file__), "..", "src"))
from t2sql.llm import arctic  # noqa: E402

SCHEMA = ("CREATE TABLE customers (\n    id INTEGER,\n    name TEXT, -- example: ['Ann', 'Bob']\n"
          "    city TEXT, -- example: ['CHARLESTON', 'Boston']\n    PRIMARY KEY (id)\n);")


def post(base, model, **payload):
    t = time.time()
    r = httpx.post(f"{base}/chat/completions", json={"model": model, **payload}, timeout=300)
    r.raise_for_status()
    return r.json()["choices"][0]["message"], time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arctic", default="http://localhost:8001/v1")
    ap.add_argument("--orch", default="http://localhost:8002/v1")
    ap.add_argument("--arctic-model", default="arctic")
    ap.add_argument("--orch-model", default="orchestrator")
    a = ap.parse_args()
    ok = True

    msgs = arctic.build_messages(SCHEMA, "How many customers live in CHARLESTON?")
    msg, dt = post(a.arctic, a.arctic_model, messages=msgs, temperature=0, max_tokens=2048)
    sql = arctic.parse_output(msg["content"])
    print(f"[arctic] {dt:.1f}s -> parsed SQL: {sql!r}")
    ok &= bool(sql and "select" in sql.lower())

    tools = [{"type": "function", "function": {"name": "find_value", "description": "Find where a literal is stored.",
              "parameters": {"type": "object", "properties": {"value": {"type": "string"}}, "required": ["value"]}}}]
    extra = {"chat_template_kwargs": {"enable_thinking": False}}
    msg, dt = post(a.orch, a.orch_model, messages=[
        {"role": "system", "content": "Ground the question with tools. Never write SQL."},
        {"role": "user", "content": "Where is the value 'Charleston' stored?"}],
        tools=tools, tool_choice="auto", temperature=0, max_tokens=256, **extra)
    calls = msg.get("tool_calls") or []
    print(f"[orchestrator/tools] {dt:.1f}s -> tool_calls: {json.dumps(calls)[:200]}")
    ok &= bool(calls)

    schema = {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}
    msg, dt = post(a.orch, a.orch_model, messages=[{"role": "user", "content": 'Reply with JSON {"x": 3}.'}],
                   response_format={"type": "json_schema", "json_schema": {"name": "t", "schema": schema}},
                   temperature=0, max_tokens=64, **extra)
    print(f"[orchestrator/json] {dt:.1f}s -> {msg['content']!r}")
    try:
        ok &= json.loads(msg["content"]) == {"x": 3}
    except Exception:
        ok = False
    print("ALL OK" if ok else "SOMETHING FAILED (see above)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

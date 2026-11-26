"""Orchestrator model: prompts, JSON-protocol helpers, orient / judge calls and the tool-calling loop.
The orchestrator plans, interprets results and judges. It never writes final SQL."""
from __future__ import annotations

import json
from typing import TYPE_CHECKING

from ..notes import Notes
from ..tools.registry import call_tool, merge_into_notes, tool_specs
from .client import ChatClient, LLMError, extract_json

if TYPE_CHECKING:
    from ..context import Deadline, RunContext

ORIENT_SCHEMA = {
    "type": "object",
    "properties": {
        "candidate_tables": {"type": "array", "items": {"type": "string"}},
        "entities": {"type": "array", "items": {"type": "object", "properties": {
            "text": {"type": "string"},
            "kind": {"type": "string", "enum": ["value", "metric", "column", "time", "other"]}},
            "required": ["text", "kind"]}},
        "ambiguities": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["candidate_tables", "entities", "ambiguities"],
}
JUDGE_SCHEMA = {"type": "object", "properties": {"choice": {"type": "integer"}, "reason": {"type": "string"}},
                "required": ["choice", "reason"]}

ORIENT_SYSTEM = ("You are the planning component of a text-to-SQL system. You never write SQL. "
                 "You read a question and a compact database catalog and reply with JSON only.")
LEARN_SYSTEM = (
    "You are the orchestrator of a text-to-SQL system. You NEVER write SQL for the final answer; a separate "
    "SQL expert does that. Your job is to ground the question in the real database with tools, then call "
    "`finish`.\n"
    "Rules:\n"
    "- Use find_value to locate where a literal lives and how it is spelled (case/format may differ).\n"
    "- Use search_columns when a concept could map to several columns; use distinct_values to compare them.\n"
    "- Use check_join before relying on a join that is not a declared foreign key.\n"
    "- Use ask_sql only when a probe needs a join or aggregate; phrase it as a natural-language question "
    "with a small list of tables.\n"
    "- Be economical: at most {max_calls} tool calls. Call `finish` as soon as the entities are grounded.\n"
    "- In `finish`, resolve every ambiguity by choosing the most plausible interpretation, one line each."
)
JSON_PROTOCOL = (
    "\nTo use a tool, reply with ONLY a JSON object: {{\"tool\": \"<name>\", \"arguments\": {{...}}}}.\n"
    "Available tools:\n{tools}"
)


def _chat_json(ctx: "RunContext", messages: list[dict], schema: dict, name: str, timeout_s: float,
               max_tokens: int = 600) -> dict | None:
    """JSON from the orchestrator: schema-constrained when supported, else best-effort extraction."""
    if ctx.orch is None:
        return None
    rf = {"type": "json_schema", "json_schema": {"name": name, "schema": schema}} if ctx.cfg.use_json_schema else None
    for fmt in ([rf, None] if rf else [None]):
        try:
            resp = ctx.orch.chat(messages, temperature=0.0, max_tokens=max_tokens, response_format=fmt,
                                 timeout_s=timeout_s)
            ctx.counters["orch_calls"] += 1
            data = extract_json(resp.choices[0].content)
            if data is not None:
                return data
        except LLMError as e:
            ctx.counters["orch_errors"] += 1
            ctx.log("orchestrator_error", where=name, error=str(e)[:200])
            if "bad request" not in str(e):
                return None
    return None


def orient_call(ctx: "RunContext", question: str, evidence: str, catalog_text: str) -> dict | None:
    user = (f"Question: {question}\n" + (f"Evidence: {evidence}\n" if evidence else "") +
            f"\nCatalog (table(column type, ...)):\n{catalog_text}\n\n"
            "Return JSON with:\n"
            "- candidate_tables: every table that might be needed (prefer recall over precision)\n"
            "- entities: things in the question to ground in the data; kind=value for literals that would "
            "appear in a cell (names, places, codes), metric for measures, column for attributes, time for "
            "dates/periods, other otherwise\n"
            "- ambiguities: short strings naming terms that could map to several columns or tables")
    return _chat_json(ctx, [{"role": "system", "content": ORIENT_SYSTEM}, {"role": "user", "content": user}],
                      ORIENT_SCHEMA, "orient", timeout_s=ctx.cfg.orchestrator.timeout_s)


def judge_call(ctx: "RunContext", question: str, options: list[tuple[str, str]]) -> int | None:
    """Pick the best of several candidate answers (sql, result preview). Returns an index or None."""
    body = "\n\n".join(f"[{i}] SQL: {sql}\nResult preview:\n{prev}" for i, (sql, prev) in enumerate(options))
    user = (f"Question: {question}\n\nSeveral SQL candidates returned different results.\n{body}\n\n"
            "Which candidate best answers the question as literally asked (right columns, right filters, "
            "no missing or extra information)? Reply JSON: {\"choice\": <index>, \"reason\": \"...\"}")
    data = _chat_json(ctx, [{"role": "system", "content": "You judge SQL candidates. Reply with JSON only."},
                            {"role": "user", "content": user}], JUDGE_SCHEMA, "judge",
                      timeout_s=ctx.cfg.orchestrator.timeout_s, max_tokens=200)
    try:
        idx = int(data["choice"]) if data else None
    except (KeyError, TypeError, ValueError):
        return None
    return idx if idx is not None and 0 <= idx < len(options) else None


# ----------------------------------------------------------------------------------------------
def parse_json_tool_call(text: str | None) -> tuple[str, dict] | None:
    data = extract_json(text)
    if not data:
        return None
    name = data.get("tool") or data.get("name")
    args = data.get("arguments") or data.get("args") or data.get("parameters") or {}
    return (str(name), args) if name and isinstance(args, dict) else None


def apply_finish(ctx: "RunContext", notes: Notes, args: dict) -> None:
    for t in args.get("linked_tables") or []:
        real = ctx.catalog.find_table(str(t))
        if real and real.name not in notes.linked_tables:
            notes.linked_tables.append(real.name)
    for line in args.get("column_notes") or []:
        s = str(line)
        if ":" in s and "." in s.split(":", 1)[0]:
            k, v = s.split(":", 1)
            notes.column_notes[k.strip()] = v.strip()
        elif s.strip():
            notes.extra_hints.append(f"Hint: {s.strip()}")
    for r in args.get("resolutions") or []:
        if str(r).strip():
            notes.resolutions.append(str(r).strip())


def run_tool_loop(ctx: "RunContext", question: str, evidence: str, notes: Notes, context_text: str,
                  deadline: "Deadline") -> str:
    """Budgeted tool-calling loop. Returns a stop reason. Notes are filled from tool output."""
    bud = ctx.cfg.budgets
    specs = tool_specs(ctx.cfg.features.subquestions)
    names = {s["function"]["name"] for s in specs}
    system = LEARN_SYSTEM.format(max_calls=bud.learn_max_tool_calls)
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": f"Question: {question}\n" + (f"Evidence: {evidence}\n" if evidence else "")
                 + context_text}]
    native, invalid = True, 0
    used = 0
    while True:
        if deadline.expired():
            return "time_budget"
        if used >= bud.learn_max_tool_calls:
            return "tool_budget"
        try:
            kw = dict(temperature=0.0, max_tokens=ctx.cfg.orchestrator.max_tokens,
                      timeout_s=max(1.0, min(ctx.cfg.orchestrator.timeout_s, deadline.remaining())))
            if native:
                resp = ctx.orch.chat(messages, tools=specs, tool_choice="auto", **kw)
            else:
                resp = ctx.orch.chat(messages, **kw)
            ctx.counters["orch_calls"] += 1
        except LLMError as e:
            ctx.counters["orch_errors"] += 1
            if native and "bad request" in str(e):          # server without tool support -> JSON protocol
                native = False
                messages[0]["content"] += JSON_PROTOCOL.format(tools=json.dumps(
                    [{"name": s["function"]["name"], "description": s["function"]["description"],
                      "parameters": s["function"]["parameters"]["properties"]} for s in specs]))
                continue
            ctx.log("orchestrator_error", where="tool_loop", error=str(e)[:200])
            return "orchestrator_error"
        choice = resp.choices[0]
        calls = [(c.id, c.name, c.arguments) for c in choice.tool_calls]
        if not calls:
            parsed = parse_json_tool_call(choice.content)
            if parsed:
                calls = [("json_call", parsed[0], parsed[1])]
        calls = [c for c in calls if c[1] in names or c[1] == "finish"]
        if not calls:
            invalid += 1
            ctx.counters["orch_invalid"] += 1
            if invalid >= 2:
                return "invalid_output"
            messages.append({"role": "assistant", "content": choice.content or ""})
            messages.append({"role": "user", "content": "Reply with a tool call (or call finish)."})
            continue
        if native:
            messages.append({"role": "assistant", "content": None, "tool_calls": [
                {"id": cid, "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
                for cid, n, a in calls[:2]]})
        else:
            messages.append({"role": "assistant", "content": choice.content or json.dumps(
                {"tool": calls[0][1], "arguments": calls[0][2]})})
        for cid, name, args in calls[:2]:
            if name == "finish":
                apply_finish(ctx, notes, args)
                ctx.log("tool", name="finish", args=args)
                return "finish"
            used += 1
            ctx.counters["tool_calls"] += 1
            result = call_tool(ctx, name, args)
            merge_into_notes(notes, result)
            ctx.log("tool", name=name, args=args, ok=result.ok, out=result.text[:300])
            payload = result.text if native else f"TOOL RESULT ({name}): {result.text}"
            if native:
                messages.append({"role": "tool", "tool_call_id": cid, "content": payload})
            else:
                messages.append({"role": "user", "content": payload})
            if used >= bud.learn_max_tool_calls or deadline.expired():
                break

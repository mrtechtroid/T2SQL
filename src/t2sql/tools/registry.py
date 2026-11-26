"""Tool schemas exposed to the orchestrator + dispatch + merging probe results into Notes."""
from __future__ import annotations

from typing import TYPE_CHECKING

from ..notes import Notes
from . import probes
from .probes import ProbeResult

if TYPE_CHECKING:
    from ..context import RunContext


def _fn(name: str, desc: str, props: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": required}}}


_STR = {"type": "string"}
_STRS = {"type": "array", "items": {"type": "string"}}

TOOLS: dict[str, dict] = {
    "describe_table": _fn("describe_table", "Columns, types, keys, row count and example values of one table.",
                          {"table": _STR}, ["table"]),
    "sample_rows": _fn("sample_rows", "A few raw rows of a table.", {"table": _STR, "n": {"type": "integer"}}, ["table"]),
    "search_columns": _fn("search_columns", "Keyword search over table and column names.",
                          {"keywords": _STRS}, ["keywords"]),
    "find_value": _fn("find_value", "Find where a literal (e.g. a place or person name) is stored and how it is spelled.",
                      {"value": _STR, "tables": _STRS}, ["value"]),
    "distinct_values": _fn("distinct_values", "Distinct values of one column, optionally containing a substring.",
                           {"table": _STR, "column": _STR, "contains": _STR}, ["table", "column"]),
    "check_join": _fn("check_join", "Test whether left_table.left_column joins to right_table.right_column (key overlap on a sample).",
                      {"left_table": _STR, "left_column": _STR, "right_table": _STR, "right_column": _STR},
                      ["left_table", "left_column", "right_table", "right_column"]),
    "ask_sql": _fn("ask_sql", "Ask the SQL expert a small natural-language data question over a few tables "
                   "(joins/aggregates). Returns the validated SQL and a result preview. Never ask it for the final answer.",
                   {"question": _STR, "tables": _STRS}, ["question", "tables"]),
    "finish": _fn("finish", "Finish exploration. List the tables needed, short notes on what key columns mean, "
                  "and one resolution line per ambiguity.",
                  {"linked_tables": _STRS, "column_notes": _STRS, "resolutions": _STRS}, ["linked_tables"]),
}


def tool_specs(subquestions: bool) -> list[dict]:
    return [v for k, v in TOOLS.items() if subquestions or k != "ask_sql"]


def call_tool(ctx: "RunContext", name: str, args: dict) -> ProbeResult:
    try:
        if name == "describe_table":
            return probes.describe_table(ctx, args.get("table", ""))
        if name == "sample_rows":
            return probes.sample_rows(ctx, args.get("table", ""), args.get("n", 3))
        if name == "search_columns":
            kws = args.get("keywords") or []
            return probes.search_columns(ctx, [kws] if isinstance(kws, str) else kws)
        if name == "find_value":
            return probes.find_value(ctx, str(args.get("value", "")), args.get("tables") or None)
        if name == "distinct_values":
            return probes.distinct_values(ctx, args.get("table", ""), args.get("column", ""), args.get("contains"))
        if name == "check_join":
            return probes.check_join(ctx, args.get("left_table", ""), args.get("left_column", ""),
                                     args.get("right_table", ""), args.get("right_column", ""))
        if name == "ask_sql":
            fn = getattr(ctx, "ask_sql_fn", None)
            if fn is None:
                return ProbeResult(False, "ask_sql is not available")
            return fn(str(args.get("question", "")), [str(t) for t in (args.get("tables") or [])])
    except Exception as e:  # a probe must never crash the run
        return ProbeResult(False, f"tool error: {type(e).__name__}: {e}")
    return ProbeResult(False, f"unknown tool {name!r}")


def merge_into_notes(notes: Notes, result: ProbeResult) -> None:
    """Deterministic evidence capture: notes are built from tool output, not from model prose."""
    d = result.data
    kind = d.get("kind")
    if kind == "values":
        if d["hits"]:
            for h in d["hits"]:
                notes.add_value(h)
            notes.ungrounded = [t for t in notes.ungrounded if t.lower() != d["term"].lower()]
        elif d["term"] not in notes.ungrounded:
            notes.ungrounded.append(d["term"])
    elif kind == "join" and d.get("good"):
        notes.add_join(d["evidence"])
    elif kind == "finding":
        notes.findings.append(d["text"])

"""Arctic-Text2SQL-R1 in its native prompt layout (OmniSQL/Arctic format) + output parsing.

Isolated here on purpose: if your Arctic checkpoint was trained with a different template, this is the
only file to change. Template verified against the layout used by Arctic-Text2SQL-R1 evaluation data:
system = "You are a data science expert...", user = Database Engine / Database Schema / Question /
Instructions / Output Format. Hints and evidence go into the *Question* slot (OmniSQL's "external
knowledge" convention), never into a new section.
"""
from __future__ import annotations

import re

from ..sql.dialect import clean_sql

TEMPLATE_VERSION = "arctic-r1/omnisql-2025"

SYSTEM_PROMPT = (
    "You are a data science expert. Below, you are provided with a database schema and a natural "
    "language question. Your task is to understand the schema and generate a valid SQL query to "
    "answer the question."
)

USER_TEMPLATE = """Database Engine:
SQLite

Database Schema:
```sql
{schema}
```

Question:
{question}

Instructions:
- Make sure you only output the information that is asked in the question.
- If the question asks for a specific column, make sure to only include that column in the SELECT clause, nothing more.
- The generated query should return all of the information asked in the question without any missing or extra information.
- Before generating the final SQL query, please think through the steps of how to write the query.

Output Format:
In your answer, please enclose the generated SQL query in a code block:
```sql
-- Your SQL query
```"""


def build_question_slot(question: str, hints: list[str] | None = None, evidence: str = "") -> str:
    parts = [p for p in [evidence.strip()] + [h.strip() for h in (hints or [])] if p]
    return ("\n".join(parts) + "\n" + question.strip()) if parts else question.strip()


def build_messages(schema: str, question: str, hints: list[str] | None = None,
                   evidence: str = "") -> list[dict]:
    user = USER_TEMPLATE.format(schema=schema.strip(), question=build_question_slot(question, hints, evidence))
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def repair_block(failed_sql: str, error: str, suggestions: str = "") -> str:
    """Repair feedback goes in the same Question slot, so the trained layout is untouched."""
    lines = ["A previous attempt failed.", "Previous SQL:", failed_sql.strip(), f"Error: {error.strip()}"]
    if suggestions:
        lines.append(f"Closest schema names: {suggestions}")
    lines.append("Write a corrected SQL query.")
    return "\n".join(lines)


_ANSWER = re.compile(r"<answer>(.*?)(?:</answer>|$)", re.S | re.I)
_FENCE = re.compile(r"```(?:sql|sqlite)?[ \t]*\n(.*?)```", re.S | re.I)


def _has_code(sql: str) -> bool:
    return bool(re.sub(r"--[^\n]*", "", sql).strip())


def parse_output(text: str | None) -> str | None:
    """Extract the final SQL from `<think>…</think><answer>```sql … ```</answer>` (or a bare fence)."""
    if not text:
        return None
    tail = text.split("</think>")[-1] if "</think>" in text else text
    m = _ANSWER.search(tail)
    body = m.group(1) if m else tail
    blocks = [b for b in _FENCE.findall(body) if _has_code(b)]
    if not blocks and m is None:
        blocks = [b for b in _FENCE.findall(text) if _has_code(b)]
    if blocks:
        return clean_sql(blocks[-1]) or None
    if m and re.match(r"\s*(select|with)\b", body, re.I):
        return clean_sql(body) or None
    return None

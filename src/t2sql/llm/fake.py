"""Scripted chat clients for tests / offline demos (no model required)."""
from __future__ import annotations

import json
from typing import Callable

from .client import ChatResponse, Choice, ToolCall


def text_response(*contents: str) -> ChatResponse:
    return ChatResponse([Choice(c, [], "stop") for c in contents])


def tool_response(name: str, arguments: dict, call_id: str = "c1") -> ChatResponse:
    return ChatResponse([Choice(None, [ToolCall(call_id, name, arguments)], "tool_calls")])


def arctic_answer(sql: str) -> str:
    return f"<think>reasoning</think>\n<answer>\n```sql\n{sql}\n```\n</answer>"


class FakeChat:
    """handler(messages, **kwargs) -> ChatResponse | str | list[str] | None (None => LLMError-like failure)."""

    def __init__(self, handler: Callable[..., object]):
        self.handler = handler
        self.calls = 0
        self.log: list[dict] = []

    def chat(self, messages, **kw) -> ChatResponse:
        self.calls += 1
        self.log.append({"messages": messages, **kw})
        out = self.handler(messages, **kw)
        if isinstance(out, ChatResponse):
            return out
        if isinstance(out, str):
            return text_response(out)
        if isinstance(out, list):
            return text_response(*out)
        raise RuntimeError("fake handler returned nothing")

    def last_user(self) -> str:
        return self.log[-1]["messages"][-1]["content"]


def scripted(*responses) -> FakeChat:
    """Replay responses in order (last one repeats)."""
    it = list(responses)

    def handler(messages, **kw):
        return it.pop(0) if len(it) > 1 else it[0]
    return FakeChat(handler)

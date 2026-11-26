"""Minimal OpenAI-compatible chat client (vLLM, Ollama, hosted) with retries; plus JSON helpers."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from ..config import EndpointConfig


class LLMError(Exception):
    pass


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class Choice:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None


@dataclass
class ChatResponse:
    choices: list[Choice]
    usage: dict = field(default_factory=dict)


class ChatClient(Protocol):
    calls: int

    def chat(self, messages: list[dict], *, tools: list[dict] | None = None, tool_choice: str | None = None,
             temperature: float | None = None, top_p: float | None = None, max_tokens: int | None = None,
             n: int = 1, response_format: dict | None = None, timeout_s: float | None = None,
             extra_body: dict | None = None) -> ChatResponse: ...


def parse_tool_arguments(raw: Any) -> dict:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        val = json.loads(raw)
        return val if isinstance(val, dict) else {}
    except (TypeError, json.JSONDecodeError):
        return extract_json(str(raw)) or {}


def extract_json(text: str | None) -> dict | None:
    """Best-effort: pull the first JSON object out of free text / fenced output."""
    if not text:
        return None
    s = re.sub(r"```(?:json)?", "", text).strip()
    start = s.find("{")
    while start != -1:
        for end in range(len(s), start, -1):
            if s[end - 1] != "}":
                continue
            try:
                val = json.loads(s[start:end])
                if isinstance(val, dict):
                    return val
            except json.JSONDecodeError:
                continue
        start = s.find("{", start + 1)
    return None


class OpenAICompatClient:
    def __init__(self, cfg: EndpointConfig, http: httpx.Client | None = None, retries: int = 2):
        self.cfg = cfg
        self.http = http or httpx.Client()
        self.retries = retries
        self.calls = 0
        self.completion_tokens = 0

    def chat(self, messages, *, tools=None, tool_choice=None, temperature=None, top_p=None,
             max_tokens=None, n=1, response_format=None, timeout_s=None, extra_body=None) -> ChatResponse:
        c = self.cfg
        payload: dict[str, Any] = {
            "model": c.model, "messages": messages,
            "temperature": c.temperature if temperature is None else temperature,
            "top_p": c.top_p if top_p is None else top_p,
            "max_tokens": max_tokens or c.max_tokens, "n": n,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice or "auto"
        if response_format:
            payload["response_format"] = response_format
        payload.update(c.extra_body)
        if extra_body:
            payload.update(extra_body)
        url = c.base_url.rstrip("/") + "/chat/completions"
        headers = {"Authorization": f"Bearer {c.api_key}"}
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                r = self.http.post(url, json=payload, headers=headers, timeout=timeout_s or c.timeout_s)
                if r.status_code >= 500:
                    raise LLMError(f"server error {r.status_code}: {r.text[:200]}")
                if r.status_code >= 400:
                    raise LLMError(f"bad request {r.status_code}: {r.text[:300]}")
                data = r.json()
                break
            except (httpx.TransportError, LLMError) as e:
                last = e
                if isinstance(e, LLMError) and "bad request" in str(e):
                    raise
                time.sleep(min(0.5 * 2 ** attempt, 3.0))
        else:
            raise LLMError(f"chat failed after {self.retries + 1} attempts: {last}")
        self.calls += 1
        usage = data.get("usage") or {}
        self.completion_tokens += int(usage.get("completion_tokens") or 0)
        choices = []
        for ch in data.get("choices", []):
            msg = ch.get("message") or {}
            tcs = [ToolCall(tc.get("id") or f"call_{i}", (tc.get("function") or {}).get("name", ""),
                            parse_tool_arguments((tc.get("function") or {}).get("arguments")))
                   for i, tc in enumerate(msg.get("tool_calls") or [])]
            choices.append(Choice(msg.get("content"), tcs, ch.get("finish_reason")))
        return ChatResponse(choices, usage)

"""Per-question run context: config, adapter, model clients, budgets, trace and failure log."""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

from .config import Config
from .db.base import DBAdapter
from .glossary import Glossary
from .llm.client import ChatClient
from .models import Catalog


class Deadline:
    def __init__(self, seconds: float, clock: Callable[[], float] = time.monotonic):
        self.clock = clock
        self.end = clock() + seconds

    def remaining(self) -> float:
        return max(0.0, self.end - self.clock())

    def expired(self) -> bool:
        return self.remaining() <= 0.0


@dataclass
class RunContext:
    cfg: Config
    adapter: DBAdapter
    arctic: ChatClient | None
    orch: ChatClient | None
    glossary: Glossary = field(default_factory=Glossary)
    clock: Callable[[], float] = time.monotonic
    trace: list[dict] = field(default_factory=list)
    failures: list[dict] = field(default_factory=list)
    counters: Counter = field(default_factory=Counter)
    sample_cache: dict = field(default_factory=dict)
    started: float = 0.0
    deadline: Deadline | None = None          # Learn-stage deadline (probes honour it)
    ask_sql_fn: Callable | None = None       # injected by the pipeline for the ask_sql tool

    def __post_init__(self) -> None:
        self.started = self.clock()

    @property
    def catalog(self) -> Catalog:
        return self.adapter.catalog()

    @property
    def target(self) -> str:
        return self.adapter.dialect

    def log(self, stage: str, **data) -> None:
        self.trace.append({"t": round(self.clock() - self.started, 3), "stage": stage, **data})

    def fail(self, kind: str, **data) -> None:
        self.failures.append({"kind": kind, **data})
        self.counters[f"fail:{kind}"] += 1

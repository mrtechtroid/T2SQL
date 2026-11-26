"""Configuration: nested dataclasses, loadable from YAML, overridable from a dict."""
from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class EndpointConfig:
    base_url: str = "http://localhost:8001/v1"
    model: str = "arctic"
    api_key: str = "EMPTY"
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 4096
    timeout_s: float = 120.0
    extra_body: dict = field(default_factory=dict)


@dataclass
class DBConfig:
    engine: str = "sqlite"            # sqlite | postgres | mysql
    path: str | None = None           # sqlite file
    dsn: str | None = None            # postgres DSN; or leave empty and use the fields below
    host: str = "localhost"
    port: int | None = None
    user: str | None = None
    password: str | None = None
    database: str | None = None
    schema: str | None = None         # postgres schema (default "public")


@dataclass
class Budgets:
    learn_max_tool_calls: int = 12
    learn_max_seconds: float = 30.0
    probe_timeout_s: float = 3.0
    row_limit: int = 10               # rows shown/returned in previews and dry runs
    fingerprint_row_limit: int = 1000  # rows hashed for voting only (never shown to a model)
    statement_timeout_s: float = 10.0
    n_candidates: int = 1
    max_repair_rounds: int = 3
    max_disagreement_rounds: int = 1
    max_tables_in_prompt: int = 12
    max_cols_per_table: int = 80
    sample_values_per_col: int = 2
    sample_temperature: float = 0.8   # used only when n_candidates > 1
    sample_top_p: float = 0.95


@dataclass
class Features:
    orient: bool = True
    learn: bool = True                # deterministic probes + orchestrator loop
    subquestions: bool = True         # orchestrator may ask Arctic sub-questions
    value_probe: bool = True
    sampling: bool = True             # honour n_candidates > 1
    disagreement: bool = True         # probe + regenerate on disagreement / suspicious results
    repair: bool = True

    @classmethod
    def preset(cls, name: str) -> "Features":
        """v0..v3 follow the build order of the design document."""
        name = name.lower()
        off = dict(orient=False, learn=False, subquestions=False, value_probe=False,
                   sampling=False, disagreement=False)
        if name == "v0":
            return cls(**off)
        if name == "v1":
            return cls(**{**off, "orient": True})
        if name == "v2":
            return cls(**{**off, "orient": True, "learn": True, "subquestions": True, "value_probe": True})
        if name in ("v3", "full"):
            return cls()
        raise ValueError(f"unknown feature preset {name!r} (use v0|v1|v2|v3)")


@dataclass
class Config:
    arctic: EndpointConfig = field(default_factory=lambda: EndpointConfig(
        base_url="http://localhost:8001/v1", model="arctic", max_tokens=4096, timeout_s=180.0))
    orchestrator: EndpointConfig = field(default_factory=lambda: EndpointConfig(
        base_url="http://localhost:8002/v1", model="orchestrator", max_tokens=768, timeout_s=30.0,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}}))
    db: DBConfig = field(default_factory=DBConfig)
    budgets: Budgets = field(default_factory=Budgets)
    features: Features = field(default_factory=Features)
    glossary_path: str | None = None
    use_json_schema: bool = True      # ask vLLM for schema-constrained JSON from the orchestrator
    log_dir: str | None = None


def _build(cls: type, data: dict[str, Any]) -> Any:
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise ValueError(f"unknown config keys for {cls.__name__}: {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    for f in dataclasses.fields(cls):
        if f.name not in data:
            continue
        val, typ = data[f.name], hints[f.name]
        if dataclasses.is_dataclass(typ) and isinstance(val, dict):
            base = dataclasses.asdict(getattr(cls(), f.name))
            kwargs[f.name] = _build(typ, {**base, **val})
        else:
            kwargs[f.name] = val
    return cls(**kwargs)


def _deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> Config:
    data: dict[str, Any] = {}
    if path:
        data = yaml.safe_load(Path(path).read_text()) or {}
    if overrides:
        data = _deep_merge(data, overrides)
    if isinstance(data.get("features"), str):
        data["features"] = dataclasses.asdict(Features.preset(data["features"]))
    return _build(Config, data)

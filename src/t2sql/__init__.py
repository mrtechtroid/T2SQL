"""t2sql: autonomous online text-to-SQL (Arctic-Text2SQL-R1 + small orchestrator)."""
__version__ = "0.1.0"


def __getattr__(name):  # lazy re-exports keep `import t2sql` cheap
    if name in ("Config", "load_config"):
        from . import config
        return getattr(config, name)
    if name in ("Pipeline", "PipelineResult"):
        from . import pipeline
        return getattr(pipeline, name)
    raise AttributeError(name)

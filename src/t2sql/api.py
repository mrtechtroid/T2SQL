"""Thin FastAPI wrapper: POST /ask, GET /health, GET /schema."""

from .config import Config
from .pipeline import Pipeline


def create_app(cfg: Config, pipeline: Pipeline | None = None):
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel

    pipe = pipeline or Pipeline(cfg)
    app = FastAPI(title="t2sql", version="0.1.0")

    class AskBody(BaseModel):
        question: str
        evidence: str = ""

    @app.get("/health")
    def health():
        return {"status": "ok", "engine": cfg.db.engine}

    @app.get("/schema")
    def schema():
        from .db.factory import open_adapter
        from .schema.compress import compress_catalog
        ad = open_adapter(cfg.db)
        try:
            return {"catalog": compress_catalog(ad.catalog())[0]}
        finally:
            ad.close()

    @app.post("/ask")
    def ask(body: AskBody):
        if not body.question.strip():
            raise HTTPException(422, "question must not be empty")
        return pipe.run(body.question, body.evidence).to_dict()

    return app

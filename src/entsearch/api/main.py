"""HTTP API. The experiment config is chosen with the ENTSEARCH_CONFIG environment variable."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

from entsearch.config import ExperimentConfig
from entsearch.generate.answer import Pipeline
from entsearch.models import BaselineAnswer, RetrievedChunk

DEFAULT_CONFIG = "configs/experiments/e0_baseline.yaml"
state: dict[str, Pipeline] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = ExperimentConfig.from_yaml(Path(os.environ.get("ENTSEARCH_CONFIG", DEFAULT_CONFIG)))
    state["pipeline"] = Pipeline(config)
    yield
    state.clear()


app = FastAPI(title="entsearch", lifespan=lifespan)


class Query(BaseModel):
    question: str = Field(min_length=1)
    k: int | None = Field(default=None, ge=1, le=100)


@app.get("/health")
def health() -> dict[str, str]:
    cfg = state["pipeline"].config
    return {"status": "ok", "experiment": cfg.name, "collection": cfg.collection}


@app.post("/search")
def search(q: Query) -> list[RetrievedChunk]:
    return state["pipeline"].retrieve(q.question, q.k)


@app.post("/answer")
def answer(q: Query) -> BaselineAnswer:
    return state["pipeline"].answer(q.question)

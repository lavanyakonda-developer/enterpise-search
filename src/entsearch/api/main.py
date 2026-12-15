"""HTTP API over the cited-answer pipeline.

Settings come from the environment: ENTSEARCH_CONFIG (experiment config), ENTSEARCH_TRACING
(1 to send spans to Phoenix) and PHOENIX_COLLECTOR_ENDPOINT.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from opentelemetry import trace
from pydantic import BaseModel, Field

from entsearch import tracing
from entsearch.config import ExperimentConfig
from entsearch.generate.answer import Pipeline
from entsearch.index.qdrant_store import point_id
from entsearch.models import Chunk, CitedAnswer, RetrievedChunk
from entsearch.retrieve.retriever import Mode

DEFAULT_CONFIG = "configs/experiments/e6_cited.yaml"
state: dict[str, Pipeline] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = ExperimentConfig.from_yaml(Path(os.environ.get("ENTSEARCH_CONFIG", DEFAULT_CONFIG)))
    if os.environ.get("ENTSEARCH_TRACING", "1") == "1":
        endpoint = os.environ.get("PHOENIX_COLLECTOR_ENDPOINT", "http://localhost:6006")
        tracing.setup(project=config.name, endpoint=f"{endpoint.rstrip('/')}/v1/traces")
    state["pipeline"] = Pipeline(config)
    yield
    state.clear()


app = FastAPI(title="entsearch", lifespan=lifespan)


class Query(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    k: int | None = Field(default=None, ge=1, le=100)
    mode: Mode | None = None  # retriever override; None uses the config
    rerank: bool = True


class ChunkContext(BaseModel):
    chunk: Chunk
    before: list[Chunk]  # neighbouring chunks of the same document, in order
    after: list[Chunk]


def pipeline() -> Pipeline:
    return state["pipeline"]


@app.get("/health")
def health() -> dict[str, str | int]:
    cfg = pipeline().config
    return {
        "status": "ok",
        "experiment": cfg.name,
        "collection": cfg.collection,
        "k": cfg.retriever.k,
        "mode": cfg.retriever.mode,
        "rerank": cfg.retriever.rerank.model if cfg.retriever.rerank else "none",
        "generator": cfg.generator.model,
    }


@app.post("/search")
def search(q: Query) -> list[RetrievedChunk]:
    return pipeline().retrieve(q.question, q.k, mode=q.mode, rerank=q.rerank)


@app.post("/answer")
def answer(q: Query) -> CitedAnswer:
    return pipeline().answer_cited(q.question, mode=q.mode, rerank=q.rerank)


def sse(event: str, data: BaseModel | dict) -> str:
    body = data.model_dump_json() if isinstance(data, BaseModel) else json.dumps(data)
    return f"event: {event}\ndata: {body}\n\n"


def answer_events(q: Query) -> Iterator[str]:
    """Stage events: `retrieved` once the passages are known, then the validated `answer`.

    Claims are not streamed token by token: the validator may still drop or rewrite them.
    """
    pipe = pipeline()
    root = tracing.start_span(
        "answer", tracing.Kind.CHAIN, **{tracing.Attr.INPUT_VALUE: q.question}
    )
    try:
        with trace.use_span(root, end_on_exit=False):
            t0 = time.perf_counter()
            retrieved = pipe.retrieve(q.question, mode=q.mode, rerank=q.rerank)
            t1 = time.perf_counter()
        yield sse(
            "retrieved",
            {
                "passages": [r.model_dump() for r in retrieved],
                "retrieve_ms": round((t1 - t0) * 1000, 1),
            },
        )
        with trace.use_span(root, end_on_exit=False):
            ans = pipe.generate_cited(q.question, retrieved, t0, t1)
        root.set_attribute(tracing.Attr.OUTPUT_VALUE, ans.answer_text)
        root.set_attribute("answer.abstained", ans.abstained)
        root.set_attribute("answer.citation_retry", ans.check.retried)
        yield sse("answer", ans)
    except Exception as err:  # the stream has started, so report errors as an event
        root.record_exception(err)
        yield sse("error", {"detail": str(err)})
    finally:
        root.end()


@app.post("/answer/stream")
def answer_stream(q: Query) -> StreamingResponse:
    return StreamingResponse(
        answer_events(q),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/chunks/{chunk_id:path}")
def chunk(chunk_id: str, context: int = 1) -> ChunkContext:
    """A chunk plus up to `context` neighbours on each side, for the source panel."""
    doc_key, _, pos = chunk_id.rpartition("#")
    if not doc_key or not pos.isdigit():
        raise HTTPException(400, "chunk ids look like <doc key>#<position>")
    i = int(pos)
    context = max(0, min(context, 3))
    ids = [f"{doc_key}#{j}" for j in range(max(0, i - context), i + context + 1)]
    cfg = pipeline().config
    points = pipeline().qdrant.retrieve(cfg.collection, [point_id(c) for c in ids])
    found = {p.payload["chunk_id"]: Chunk.model_validate(p.payload) for p in points}
    if chunk_id not in found:
        raise HTTPException(404, "chunk not found")
    return ChunkContext(
        chunk=found[chunk_id],
        before=[found[c] for c in ids if c in found and int(c.rpartition("#")[2]) < i],
        after=[found[c] for c in ids if c in found and int(c.rpartition("#")[2]) > i],
    )

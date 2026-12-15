"""Retrieve-then-generate pipeline."""

from __future__ import annotations

import time

from qdrant_client import QdrantClient

from entsearch.config import ExperimentConfig
from entsearch.generate.citations import generate_cited, render
from entsearch.generate.llm import OllamaChat
from entsearch.generate.prompts import baseline_messages
from entsearch.index.embed import Embedder
from entsearch.models import BaselineAnswer, CitedAnswer, RetrievedChunk
from entsearch.retrieve.retriever import Retriever


class Pipeline:
    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config
        self.embedder = Embedder(config.embedder)
        self.qdrant = QdrantClient(url=config.qdrant_url)
        self.retriever = Retriever(config, self.embedder, self.qdrant)
        self.llm = OllamaChat(config.generator)

    def retrieve(self, question: str, k: int | None = None) -> list[RetrievedChunk]:
        return self.retriever.retrieve(question, k or self.config.retriever.k)

    def retrieve_docs(self, question: str, k: int) -> list[RetrievedChunk]:
        """Top k distinct documents (best chunk each), for document-level retrieval metrics."""
        return self.retriever.retrieve(question, k, distinct_docs=True)

    def answer(self, question: str) -> BaselineAnswer:
        t0 = time.perf_counter()
        retrieved = self.retrieve(question)
        t1 = time.perf_counter()
        result = self.llm.complete(baseline_messages(question, retrieved))
        t2 = time.perf_counter()
        return BaselineAnswer(
            question=question,
            answer_text=result.text,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            cached=result.cached,
            retrieved=retrieved,
            model=self.config.generator.model,
            latency_ms={
                "retrieve": round((t1 - t0) * 1000, 1),
                "generate": round((t2 - t1) * 1000, 1),
                "total": round((t2 - t0) * 1000, 1),
            },
        )

    def answer_cited(
        self, question: str, passages: list[RetrievedChunk] | None = None
    ) -> CitedAnswer:
        """Cited claims over the retrieved chunks, or over `passages` when given."""
        t0 = time.perf_counter()
        retrieved = passages if passages is not None else self.retrieve(question)
        t1 = time.perf_counter()
        abstained, claims, check, results = generate_cited(
            self.llm,
            question,
            retrieved,
            retry=self.config.generator.citation_retry,
            scope_rule=self.config.generator.scope_rule,
        )
        t2 = time.perf_counter()
        return CitedAnswer(
            question=question,
            abstained=abstained,
            claims=claims,
            answer_text=render(claims, abstained),
            retrieved=retrieved,
            model=self.config.generator.model,
            check=check,
            prompt_tokens=sum(r.prompt_tokens or 0 for r in results),
            completion_tokens=sum(r.completion_tokens or 0 for r in results),
            cached=all(r.cached for r in results),
            latency_ms={
                "retrieve": round((t1 - t0) * 1000, 1),
                "generate": round((t2 - t1) * 1000, 1),
                "total": round((t2 - t0) * 1000, 1),
            },
        )

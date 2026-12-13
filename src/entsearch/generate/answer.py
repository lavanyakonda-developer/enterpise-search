"""Retrieve-then-generate pipeline."""

from __future__ import annotations

import time

from qdrant_client import QdrantClient

from entsearch.config import ExperimentConfig
from entsearch.generate.llm import OllamaChat
from entsearch.generate.prompts import baseline_messages
from entsearch.index.embed import Embedder
from entsearch.models import BaselineAnswer, RetrievedChunk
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

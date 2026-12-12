"""Experiment configuration, loaded from configs/experiments/*.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel

from entsearch.ingest.corpus import CorpusConfig


class ChunkerConfig(BaseModel):
    strategy: Literal["fixed"] = "fixed"
    size: int
    overlap: int

    @property
    def name(self) -> str:
        return f"{self.strategy}_{self.size}_{self.overlap}"


class EmbedderConfig(BaseModel):
    model: str
    short_name: str
    device: str = "mps"
    batch_size: int = 32
    query_instruction: str = ""  # prepended to queries only, never to passages


class RetrieverConfig(BaseModel):
    mode: Literal["dense"] = "dense"
    k: int


class GeneratorConfig(BaseModel):
    provider: Literal["ollama"] = "ollama"
    model: str
    base_url: str = "http://localhost:11434"
    temperature: float = 0.0
    max_tokens: int = 512
    num_ctx: int = 8192  # context window; five 510-token chunks plus prompt fit comfortably
    think: bool = False  # reasoning mode, for models that support it


class EvalConfig(BaseModel):
    evalset_dir: Path
    retrieval_ks: list[int] = [5, 10, 20]
    judge: GeneratorConfig


class ExperimentConfig(BaseModel):
    name: str
    corpus_config: Path
    chunker: ChunkerConfig
    embedder: EmbedderConfig
    retriever: RetrieverConfig
    generator: GeneratorConfig
    eval: EvalConfig
    qdrant_url: str = "http://localhost:6333"

    @classmethod
    def from_yaml(cls, path: Path) -> ExperimentConfig:
        return cls.model_validate(yaml.safe_load(path.read_text()))

    @property
    def corpus(self) -> CorpusConfig:
        return CorpusConfig.from_yaml(self.corpus_config)

    @property
    def collection(self) -> str:
        """One Qdrant collection per (corpus, chunker, embedder): experiments share indexes."""
        return f"{self.corpus.name}__{self.chunker.name}__{self.embedder.short_name}"

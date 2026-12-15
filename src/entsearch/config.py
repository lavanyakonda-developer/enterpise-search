"""Experiment configuration, loaded from configs/experiments/*.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel

from entsearch.ingest.corpus import CorpusConfig


def deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_with_base(path: Path) -> dict:
    """Load YAML; a top-level `base:` names a parent config (relative path) to override."""
    data = yaml.safe_load(path.read_text())
    parent = data.pop("base", None)
    if parent is None:
        return data
    return deep_merge(load_with_base(path.parent / parent), data)


class ChunkerConfig(BaseModel):
    strategy: Literal["fixed", "structured"] = "fixed"
    size: int
    overlap: int  # fixed windows; structured uses it only inside an over-long unit
    header: bool = False

    @property
    def name(self) -> str:
        return f"{self.strategy}_{self.size}_{self.overlap}" + ("_h" if self.header else "")


class EmbedderConfig(BaseModel):
    model: str
    short_name: str
    device: str = "mps"
    batch_size: int = 32
    query_instruction: str = ""  # prepended to queries only, never to passages


class SparseConfig(BaseModel):
    """BM25 parameters; they shape the stored document weights, so they belong to the index."""

    k1: float = 1.2
    b: float = 0.75


class RerankConfig(BaseModel):
    model: str
    depth: int = 40  # fused chunks sent to the cross-encoder
    device: str = "mps"
    batch_size: int = 16


class RetrieverConfig(BaseModel):
    mode: Literal["dense", "bm25", "hybrid"] = "dense"
    k: int  # chunks handed to the generator
    candidates: int = 50  # per-retriever depth before fusion
    rrf_k: int = 60
    dense_exact: bool = False  # brute-force dense search instead of approximate HNSW
    hnsw_ef: int | None = None  # HNSW search width when not exact; None = Qdrant default
    rerank: RerankConfig | None = None


class GeneratorConfig(BaseModel):
    provider: Literal["ollama"] = "ollama"
    model: str
    base_url: str = "http://localhost:11434"
    temperature: float = 0.0
    max_tokens: int = 512
    num_ctx: int = 8192  # context window; five 510-token chunks plus prompt fit comfortably
    think: bool = False  # reasoning mode, for models that support it
    retry_without_thinking: bool = False  # one retry with reasoning off if output comes back empty
    answer_format: Literal["plain", "cited"] = "plain"  # cited: JSON claims, each with passage ids
    citation_retry: bool = True  # cited only: one retry with the validator's errors, then drop
    scope_rule: bool = False  # cited only: passages must be about the thing the question names


class IndexConfig(BaseModel):
    """Qdrant storage; set when a collection is created and not part of its name."""

    on_disk: bool = False  # memory-map vectors and payload instead of holding them in RAM


class EvalConfig(BaseModel):
    evalset_dir: Path
    retrieval_ks: list[int] = [5, 10, 20]
    judge: GeneratorConfig


class ExperimentConfig(BaseModel):
    name: str
    corpus_config: Path
    chunker: ChunkerConfig
    embedder: EmbedderConfig
    sparse: SparseConfig = SparseConfig()
    index: IndexConfig = IndexConfig()
    retriever: RetrieverConfig
    generator: GeneratorConfig
    eval: EvalConfig
    qdrant_url: str = "http://localhost:6333"

    @classmethod
    def from_yaml(cls, path: Path) -> ExperimentConfig:
        return cls.model_validate(load_with_base(path))

    @property
    def corpus(self) -> CorpusConfig:
        return CorpusConfig.from_yaml(self.corpus_config)

    @property
    def collection(self) -> str:
        """One Qdrant collection per (corpus, chunker, embedder): experiments share indexes."""
        return f"{self.corpus.name}__{self.chunker.name}__{self.embedder.short_name}"

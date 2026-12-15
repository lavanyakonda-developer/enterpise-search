"""Core data models shared by ingestion, retrieval, generation and evaluation."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class Source(StrEnum):
    SLACK = "slack"
    GMAIL = "gmail"
    LINEAR = "linear"
    GOOGLE_DRIVE = "google_drive"
    HUBSPOT = "hubspot"
    FIREFLIES = "fireflies"
    GITHUB = "github"
    JIRA = "jira"
    CONFLUENCE = "confluence"


class Document(BaseModel):
    """One corpus file, normalised across sources."""

    doc_id: str = Field(description="Benchmark ID (dsid_...). Not unique on its own.")
    source: Source
    folder: str = Field(description="Path between the source and the file: channel, mailbox, space")
    title: str
    text: str = Field(description="Body without the title line")
    path: str = Field(description="Path inside the release zip")
    created_at: datetime | None = None
    metadata: dict[str, str] = Field(default_factory=dict)

    @property
    def key(self) -> str:
        """Unique key: a few benchmark doc_ids are reused by two different files."""
        return f"{self.source}/{self.folder}:{self.doc_id}"


class Chunk(BaseModel):
    chunk_id: str = Field(description="<doc key>#<position>")
    doc_key: str
    doc_id: str
    source: Source
    text: str
    position: int
    chunk_strategy: str
    token_count: int
    metadata: dict[str, str] = Field(default_factory=dict)
    header: str = ""  # context prepended for embedding, BM25 and reranking; not part of `text`

    @property
    def search_text(self) -> str:
        """What retrieval models see: header plus the exact source slice."""
        return f"{self.header}\n{self.text}" if self.header else self.text


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float
    rank: int
    retriever: str


class BaselineAnswer(BaseModel):
    """Answer without citations: the plain retrieve-then-generate baseline."""

    question: str
    answer_text: str
    retrieved: list[RetrievedChunk]
    model: str
    latency_ms: dict[str, float]
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached: bool = False  # generation served from the disk cache


class Claim(BaseModel):
    """One factual statement of an answer and the passages (1-based, as numbered in the prompt)
    that support it."""

    text: str
    citations: list[int]


class CitationCheck(BaseModel):
    """What the citation validator found and did."""

    retried: bool = False
    first_problems: list[str] = []  # problems in the first attempt (empty: no retry needed)
    final_problems: list[str] = []  # problems left after the retry
    dropped_claims: list[str] = []  # claims removed because no valid citation remained


class CitedAnswer(BaseModel):
    """Answer as cited claims; answer_text is the rendered form with [n] markers."""

    question: str
    abstained: bool  # the model says the passages do not (fully) answer the question
    claims: list[Claim]
    answer_text: str
    retrieved: list[RetrievedChunk]
    model: str
    latency_ms: dict[str, float]
    check: CitationCheck
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached: bool = False

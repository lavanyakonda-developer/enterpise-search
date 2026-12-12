"""Prompt templates for answer generation."""

from __future__ import annotations

from entsearch.models import RetrievedChunk

BASELINE_SYSTEM = (
    "You answer questions about a company using only the context passages provided. "
    "If the passages do not contain the answer, say you don't have enough information. "
    "Be concise and specific."
)


def format_context(chunks: list[RetrievedChunk]) -> str:
    blocks = []
    for rc in chunks:
        c = rc.chunk
        header = f"[{rc.rank}] source={c.source} title={c.metadata.get('title', '')!r}"
        blocks.append(f"{header}\n{c.text}")
    return "\n\n".join(blocks)


def baseline_messages(question: str, chunks: list[RetrievedChunk]) -> list[dict[str, str]]:
    user = f"Context passages:\n\n{format_context(chunks)}\n\nQuestion: {question}"
    return [{"role": "system", "content": BASELINE_SYSTEM}, {"role": "user", "content": user}]

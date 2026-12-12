"""Split documents into chunks.

Token counts come from the embedding model's tokenizer, so a chunk of N tokens fits the model.
Chunk text is sliced from the original document by character offsets: citations show the
exact source wording, not text rebuilt from tokens.
"""

from __future__ import annotations

from collections.abc import Callable

from entsearch.models import Chunk, Document

# Maps text to one (start, end) character span per token, in order.
TokenOffsets = Callable[[str], list[tuple[int, int]]]


def fixed_size_chunks(doc: Document, offsets: TokenOffsets, size: int, overlap: int) -> list[Chunk]:
    """Windows of `size` tokens; consecutive windows share `overlap` tokens."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError(f"need size > 0 and 0 <= overlap < size, got {size=} {overlap=}")
    spans = offsets(doc.text)
    if not spans:
        return []
    step = size - overlap
    chunks: list[Chunk] = []
    start = 0
    while True:
        window = spans[start : start + size]
        text = doc.text[window[0][0] : window[-1][1]]
        chunks.append(
            Chunk(
                chunk_id=f"{doc.key}#{len(chunks)}",
                doc_key=doc.key,
                doc_id=doc.doc_id,
                source=doc.source,
                text=text,
                position=len(chunks),
                chunk_strategy=f"fixed_{size}_{overlap}",
                token_count=len(window),
                metadata={"title": doc.title, "folder": doc.folder, **doc.metadata},
            )
        )
        if start + size >= len(spans):
            return chunks
        start += step

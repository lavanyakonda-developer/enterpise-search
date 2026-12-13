"""Split documents into chunks.

Token counts come from the embedding model's tokenizer, so a chunk of N tokens fits the model.
Chunk text is sliced from the original document by character offsets: citations show the
exact source wording, not text rebuilt from tokens.

fixed:      sliding windows of `size` tokens with `overlap`.
structured: split at the source's natural boundaries (speaker turns, email messages, headings,
            labelled sections, dated updates, blank lines), then pack whole units up to `size`
            tokens. A unit longer than `size` on its own falls back to fixed windows.
Optional header: "source | folder | title" is prepended for retrieval models (Chunk.header),
and its tokens are subtracted from the budget so header + text still fits the model.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from entsearch.models import Chunk, Document, Source

# Maps text to one (start, end) character span per token, in order.
TokenOffsets = Callable[[str], list[tuple[int, int]]]

COMMON_BOUNDARIES = [
    r"#{1,6} ",  # markdown heading
    r"(?:-{3,}|={3,})\s*$",  # separator line
    r"[A-Z][A-Za-z ()/&-]{2,30}:(?: |$)",  # labelled section: "Impact:", "Rollout plan:"
    r"\d{4}-\d{2}-\d{2}:",  # dated update
]
SOURCE_BOUNDARIES = {
    Source.SLACK: [r"[\w.\-]{2,30}: "],  # speaker turn
    Source.GMAIL: [r"From: "],  # next message in the thread
    Source.FIREFLIES: [r"\[\d{2}:\d{2}\]"],  # transcript timestamp
}


def boundary_re(source: Source) -> re.Pattern[str]:
    alts = SOURCE_BOUNDARIES.get(source, []) + COMMON_BOUNDARIES
    return re.compile("^(?:" + "|".join(alts) + ")")


def units(text: str, source: Source) -> list[tuple[int, int]]:
    """Character spans of structural units; each starts at a boundary line or after a blank.

    Lines inside ``` code fences never start a unit, so code blocks stay whole.
    """
    pattern = boundary_re(source)
    starts = [0]
    pos = 0
    prev_blank = False
    in_fence = False
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if not in_fence and pos > 0 and stripped and (prev_blank or pattern.match(line)):
            starts.append(pos)
        if stripped.startswith("```"):
            in_fence = not in_fence
        prev_blank = not stripped
        pos += len(line)
    ends = starts[1:] + [len(text)]
    return [(s, e) for s, e in zip(starts, ends, strict=True) if text[s:e].strip()]


MAX_HEADER_TITLE_CHARS = 150  # a few Slack files carry a whole message list as their title line


def header_for(doc: Document) -> str:
    title = doc.title
    if len(title) > MAX_HEADER_TITLE_CHARS:
        title = title[:MAX_HEADER_TITLE_CHARS].rstrip() + "…"
    parts = [doc.source.value]
    if doc.folder and doc.folder != doc.title:
        parts.append(doc.folder)
    parts.append(title)
    return " | ".join(parts)


def _make_chunk(doc: Document, text: str, n_tokens: int, index: int, strategy: str, header: str):
    return Chunk(
        chunk_id=f"{doc.key}#{index}",
        doc_key=doc.key,
        doc_id=doc.doc_id,
        source=doc.source,
        text=text,
        position=index,
        chunk_strategy=strategy,
        token_count=n_tokens,
        metadata={"title": doc.title, "folder": doc.folder, **doc.metadata},
        header=header,
    )


def _windows(spans: list[tuple[int, int]], size: int, overlap: int) -> list[list[tuple[int, int]]]:
    step = size - overlap
    out = []
    start = 0
    while start < len(spans):
        out.append(spans[start : start + size])
        if start + size >= len(spans):
            break
        start += step
    return out


def _budget(doc: Document, offsets: TokenOffsets, size: int, header: bool) -> tuple[str, int]:
    if not header:
        return "", size
    h = header_for(doc)
    budget = size - len(offsets(h)) - 1  # -1 for the newline joining header and text
    if budget < 1:
        raise ValueError(f"header {h!r} leaves no room for text within {size} tokens")
    return h, budget


def fixed_size_chunks(
    doc: Document, offsets: TokenOffsets, size: int, overlap: int, header: bool = False
) -> list[Chunk]:
    """Windows of `size` tokens; consecutive windows share `overlap` tokens."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError(f"need size > 0 and 0 <= overlap < size, got {size=} {overlap=}")
    head, budget = _budget(doc, offsets, size, header)
    spans = offsets(doc.text)
    strategy = f"fixed_{size}_{overlap}" + ("_h" if header else "")
    return [
        _make_chunk(doc, doc.text[w[0][0] : w[-1][1]], len(w), i, strategy, head)
        for i, w in enumerate(_windows(spans, budget, min(overlap, budget - 1)))
    ]


def structured_chunks(
    doc: Document, offsets: TokenOffsets, size: int, overlap: int, header: bool = False
) -> list[Chunk]:
    head, budget = _budget(doc, offsets, size, header)
    strategy = f"structured_{size}" + ("_h" if header else "")
    spans = offsets(doc.text)
    # Group token spans by the unit they start in.
    unit_tokens: list[list[tuple[int, int]]] = []
    bounds = units(doc.text, doc.source)
    i = 0
    for _, end in bounds:
        toks = []
        while i < len(spans) and spans[i][0] < end:
            toks.append(spans[i])
            i += 1
        if toks:
            unit_tokens.append(toks)

    pieces: list[list[tuple[int, int]]] = []
    current: list[tuple[int, int]] = []
    for toks in unit_tokens:
        if len(toks) > budget:
            if current:
                pieces.append(current)
                current = []
            pieces.extend(_windows(toks, budget, min(overlap, budget - 1)))
        elif len(current) + len(toks) > budget:
            pieces.append(current)
            current = list(toks)
        else:
            current.extend(toks)
    if current:
        pieces.append(current)
    return [
        _make_chunk(doc, doc.text[p[0][0] : p[-1][1]], len(p), n, strategy, head)
        for n, p in enumerate(pieces)
    ]


CHUNKERS = {"fixed": fixed_size_chunks, "structured": structured_chunks}

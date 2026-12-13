"""BM25 as Qdrant sparse vectors.

Documents store the BM25 term-frequency part: tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl)).
The collection's IDF modifier makes Qdrant multiply in the inverse document frequency at query
time, so a query vector of 1.0 per term scores exactly BM25.

Tokens: lowercased, stemmed words, plus identifiers kept whole (SUP-359481, pin-snapshot,
v1.20.3) so exact-match terms survive alongside their parts.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter

import snowballstemmer

WORD_RE = re.compile(r"[a-z0-9]+(?:[-_./][a-z0-9]+)*")
PART_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    """a an and are as at be but by for from has have i if in into is it its of on or our so
    that the their then there these they this to was we were what when where which who will
    with you your""".split()
)
_stemmer = snowballstemmer.stemmer("english")


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in WORD_RE.finditer(text.lower()):
        whole = match.group()
        parts = PART_RE.findall(whole)
        if len(parts) > 1:
            tokens.append(whole)  # identifier kept intact for exact matches
        for part in parts:
            if part not in STOPWORDS:
                tokens.append(part if part.isdigit() else _stemmer.stemWord(part))
    return tokens


def term_id(term: str) -> int:
    """Stable 32-bit index for a term (no vocabulary file needed)."""
    return int.from_bytes(hashlib.blake2b(term.encode(), digest_size=4).digest(), "big")


def _merge(weights: dict[int, float]) -> tuple[list[int], list[float]]:
    indices = sorted(weights)
    return indices, [weights[i] for i in indices]


def doc_vector(
    tokens: list[str], avgdl: float, k1: float, b: float
) -> tuple[list[int], list[float]]:
    dl = len(tokens)
    weights: dict[int, float] = {}
    for term, tf in Counter(tokens).items():
        tid = term_id(term)
        # Hash collisions are vanishingly rare at this vocabulary size; add if they happen.
        weights[tid] = weights.get(tid, 0.0) + tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
    return _merge(weights)


def query_vector(tokens: list[str]) -> tuple[list[int], list[float]]:
    return _merge({term_id(t): 1.0 for t in set(tokens)})

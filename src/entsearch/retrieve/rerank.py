"""Cross-encoder reranking with a SQLite cache of (model, query, passage) scores."""

from __future__ import annotations

import hashlib
import sqlite3
import threading
from collections.abc import Callable
from pathlib import Path

from entsearch.models import Chunk

ScoreFn = Callable[[list[tuple[str, str]]], list[float]]


class ScoreCache:
    def __init__(self, path: Path, model: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model = model
        # Shared across API worker threads; the lock serialises access to the connection.
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        self.db.execute("CREATE TABLE IF NOT EXISTS score (key TEXT PRIMARY KEY, value REAL)")

    def key(self, query: str, passage: str) -> str:
        return hashlib.sha256(f"{self.model}\x00{query}\x00{passage}".encode()).hexdigest()

    def get_many(self, keys: list[str]) -> dict[str, float]:
        marks = ",".join("?" * len(keys))
        with self.lock:
            rows = self.db.execute(
                f"SELECT key, value FROM score WHERE key IN ({marks})", keys
            ).fetchall()
        return dict(rows)

    def put_many(self, items: dict[str, float]) -> None:
        with self.lock:
            self.db.executemany("INSERT OR REPLACE INTO score VALUES (?, ?)", items.items())
            self.db.commit()


def rerank_scores(
    query: str, chunks: list[Chunk], cache: ScoreCache, score: ScoreFn
) -> list[float]:
    """Relevance score per chunk, in input order; only uncached pairs reach the model."""
    if not chunks:
        return []
    keys = [cache.key(query, c.search_text) for c in chunks]
    found = cache.get_many(keys)
    missing = [(k, c) for k, c in zip(keys, chunks, strict=True) if k not in found]
    if missing:
        new = score([(query, c.search_text) for _, c in missing])
        fresh = {k: float(s) for (k, _), s in zip(missing, new, strict=True)}
        cache.put_many(fresh)
        found.update(fresh)
    return [found[k] for k in keys]


class Reranker:
    def __init__(
        self, model: str, device: str, batch_size: int, cache_dir: Path = Path("data/cache/rerank")
    ) -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model, device=device, max_length=512)
        self.batch_size = batch_size
        self.lock = threading.Lock()  # one model on one GPU: API threads take turns
        self.cache = ScoreCache(cache_dir / f"{model.replace('/', '__')}.sqlite", model)

    def _score(self, pairs: list[tuple[str, str]]) -> list[float]:
        with self.lock:
            return self.model.predict(pairs, batch_size=self.batch_size).tolist()

    def scores(self, query: str, chunks: list[Chunk]) -> list[float]:
        return rerank_scores(query, chunks, self.cache, self._score)

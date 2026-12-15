"""Local sentence-transformers embeddings with a SQLite disk cache.

The cache key is a hash of (model, text), so re-running an index build, or building another
index that shares chunks, only embeds text it has not seen before.
"""

from __future__ import annotations

import hashlib
import sqlite3
import threading
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from entsearch.config import EmbedderConfig

EncodeFn = Callable[[list[str]], np.ndarray]


class EmbeddingCache:
    def __init__(self, path: Path, model: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model = model
        # Shared across API worker threads; the lock serialises access to the connection.
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        self.db.execute("CREATE TABLE IF NOT EXISTS emb (key TEXT PRIMARY KEY, vec BLOB)")

    def key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model}\x00{text}".encode()).hexdigest()

    def get_many(self, keys: Sequence[str]) -> dict[str, np.ndarray]:
        found: dict[str, np.ndarray] = {}
        for i in range(0, len(keys), 500):
            part = list(keys[i : i + 500])
            marks = ",".join("?" * len(part))
            with self.lock:
                rows = self.db.execute(
                    f"SELECT key, vec FROM emb WHERE key IN ({marks})", part
                ).fetchall()
            for key, blob in rows:
                found[key] = np.frombuffer(blob, dtype=np.float32)
        return found

    def put_many(self, items: dict[str, np.ndarray]) -> None:
        rows = [(k, v.astype(np.float32).tobytes()) for k, v in items.items()]
        with self.lock:
            self.db.executemany("INSERT OR REPLACE INTO emb VALUES (?, ?)", rows)
            self.db.commit()


def embed_cached(texts: list[str], cache: EmbeddingCache, encode: EncodeFn) -> np.ndarray:
    """Embed texts, computing only those missing from the cache. Rows follow input order."""
    keys = [cache.key(t) for t in texts]
    found = cache.get_many(keys)
    missing = {k: t for k, t in zip(keys, texts, strict=True) if k not in found}
    if missing:
        vectors = encode(list(missing.values()))
        new = dict(zip(missing.keys(), vectors, strict=True))
        cache.put_many(new)
        found.update(new)
    return np.stack([found[k] for k in keys])


class Embedder:
    """A sentence-transformers model plus the tokenizer offsets the chunker needs."""

    def __init__(self, config: EmbedderConfig, cache_dir: Path = Path("data/cache/embeddings")):
        from sentence_transformers import SentenceTransformer

        self.config = config
        self.model = SentenceTransformer(config.model, device=config.device)
        self.cache = EmbeddingCache(cache_dir / f"{config.short_name}.sqlite", config.model)
        self.lock = threading.Lock()  # one model on one GPU: API threads take turns

    @property
    def dim(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())

    def token_offsets(self, text: str) -> list[tuple[int, int]]:
        enc = self.model.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        return [tuple(span) for span in enc["offset_mapping"]]

    def _encode(self, texts: list[str]) -> np.ndarray:
        with self.lock:
            return self.model.encode(
                texts, batch_size=self.config.batch_size, normalize_embeddings=True
            )

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return embed_cached(texts, self.cache, self._encode)

    def embed_query(self, query: str) -> np.ndarray:
        return embed_cached([self.config.query_instruction + query], self.cache, self._encode)[0]

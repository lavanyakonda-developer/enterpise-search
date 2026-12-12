"""Chat completions from a local Ollama server, cached on disk.

The cache key covers the model, messages and generation options, so a rerun with identical
inputs is free and deterministic.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path

import httpx

from entsearch.config import GeneratorConfig


class LLMCache:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Shared across API worker threads; the lock serialises access to the connection.
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        self.db.execute("CREATE TABLE IF NOT EXISTS llm (key TEXT PRIMARY KEY, response TEXT)")

    @staticmethod
    def key(request: dict) -> str:
        return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()

    def get(self, key: str) -> str | None:
        with self.lock:
            row = self.db.execute("SELECT response FROM llm WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def put(self, key: str, response: str) -> None:
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO llm VALUES (?, ?)", (key, response))
            self.db.commit()


class OllamaChat:
    def __init__(self, config: GeneratorConfig, cache_dir: Path = Path("data/cache/llm")) -> None:
        self.config = config
        self.cache = LLMCache(cache_dir / "ollama.sqlite")
        self.http = httpx.Client(base_url=config.base_url, timeout=300)

    def request(self, messages: list[dict[str, str]]) -> dict:
        return {
            "model": self.config.model,
            "messages": messages,
            "stream": False,
            "think": self.config.think,
            "options": {
                "temperature": self.config.temperature,
                "num_predict": self.config.max_tokens,
                "num_ctx": self.config.num_ctx,
                "seed": 0,
            },
        }

    def complete(self, messages: list[dict[str, str]]) -> tuple[str, bool]:
        """Return (text, served_from_cache)."""
        req = self.request(messages)
        key = self.cache.key(req)
        cached = self.cache.get(key)
        if cached is not None:
            return cached, True
        resp = self.http.post("/api/chat", json=req)
        resp.raise_for_status()
        text = resp.json()["message"]["content"].strip()
        self.cache.put(key, text)
        return text, False

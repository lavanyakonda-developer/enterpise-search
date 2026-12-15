"""Chat completions from a local Ollama server, cached on disk.

The cache key covers the model, messages, options and output schema, so a rerun with identical
inputs is free and deterministic.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path

import httpx
from pydantic import BaseModel

from entsearch.config import GeneratorConfig
from entsearch.tracing import Attr, Kind, span


class LLMResult(BaseModel):
    text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    done_reason: str | None = None  # "length" means the token budget ran out
    cached: bool = False
    latency_ms: float = 0.0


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

    def get(self, key: str) -> LLMResult | None:
        with self.lock:
            row = self.db.execute("SELECT response FROM llm WHERE key = ?", (key,)).fetchone()
        if row is None:
            return None
        return LLMResult.model_validate_json(row[0]).model_copy(update={"cached": True})

    def put(self, key: str, result: LLMResult) -> None:
        with self.lock:
            self.db.execute(
                "INSERT OR REPLACE INTO llm VALUES (?, ?)", (key, result.model_dump_json())
            )
            self.db.commit()


class OllamaChat:
    def __init__(self, config: GeneratorConfig, cache_dir: Path = Path("data/cache/llm")) -> None:
        self.config = config
        self.cache = LLMCache(cache_dir / "ollama_v2.sqlite")
        self.http = httpx.Client(base_url=config.base_url, timeout=900)

    def request(
        self,
        messages: list[dict[str, str]],
        schema: dict | None = None,
        think: bool | None = None,
    ) -> dict:
        req = {
            "model": self.config.model,
            "messages": messages,
            "stream": False,
            "think": self.config.think if think is None else think,
            "options": {
                "temperature": self.config.temperature,
                "num_predict": self.config.max_tokens,
                "num_ctx": self.config.num_ctx,
                "seed": 0,
            },
        }
        if schema is not None:
            req["format"] = schema
        return req

    def complete(
        self,
        messages: list[dict[str, str]],
        schema: dict | None = None,
        think: bool | None = None,
    ) -> LLMResult:
        """Generate (or read from cache). Empty outputs are returned but never cached."""
        req = self.request(messages, schema, think)
        with span(
            "llm",
            Kind.LLM,
            **{
                Attr.LLM_MODEL_NAME: self.config.model,
                Attr.INPUT_VALUE: messages[-1]["content"],
                Attr.LLM_INVOCATION_PARAMETERS: json.dumps(req["options"]),
            },
        ) as s:
            result = self._complete(req)
            s.set_attribute(Attr.OUTPUT_VALUE, result.text)
            s.set_attribute("llm.cached", result.cached)
            if result.prompt_tokens is not None:
                s.set_attribute(Attr.LLM_TOKEN_COUNT_PROMPT, result.prompt_tokens)
            if result.completion_tokens is not None:
                s.set_attribute(Attr.LLM_TOKEN_COUNT_COMPLETION, result.completion_tokens)
            if result.done_reason:
                s.set_attribute(Attr.LLM_FINISH_REASON, result.done_reason)
        return result

    def _complete(self, req: dict) -> LLMResult:
        key = self.cache.key(req)
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        start = time.perf_counter()
        resp = self.http.post("/api/chat", json=req)
        resp.raise_for_status()
        body = resp.json()
        result = LLMResult(
            text=body["message"]["content"].strip(),
            prompt_tokens=body.get("prompt_eval_count"),
            completion_tokens=body.get("eval_count"),
            done_reason=body.get("done_reason"),
            latency_ms=round((time.perf_counter() - start) * 1000, 1),
        )
        if result.text:
            self.cache.put(key, result)
        return result

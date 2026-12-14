"""Cold retrieval latency per pipeline variant.

Each variant is the base experiment config plus an override. Query-embedding and rerank
caches are replaced with empty temporary ones, so every timed query pays the full cost;
warm-up queries (not timed) load models first. Writes evals/results/latency/.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import yaml
from qdrant_client import QdrantClient

from entsearch.config import ExperimentConfig, deep_merge, load_with_base
from entsearch.eval.dataset import load_split
from entsearch.eval.metrics import percentile
from entsearch.index.embed import Embedder, EmbeddingCache
from entsearch.retrieve.rerank import ScoreCache
from entsearch.retrieve.retriever import Retriever


def describe(cfg: ExperimentConfig) -> str:
    r = cfg.retriever
    rerank = f" + rerank@{r.rerank.depth}" if r.rerank else ""
    return f"{r.mode}{rerank} · {cfg.embedder.short_name}"


def measure(cfg: ExperimentConfig, questions: list[str], warmup: int, tmp: Path) -> dict:
    """`tmp` must be a fresh, empty directory: caches inside it are never shared across variants."""
    embedder = Embedder(cfg.embedder)
    embedder.cache = EmbeddingCache(tmp / f"q-{cfg.embedder.short_name}.sqlite", cfg.embedder.model)
    retriever = Retriever(cfg, embedder, QdrantClient(url=cfg.qdrant_url))
    if retriever.reranker:
        rr = cfg.retriever.rerank
        retriever.reranker.cache = ScoreCache(
            tmp / f"rr-{cfg.retriever.mode}-{rr.depth}.sqlite", rr.model
        )
    for q in questions[-warmup:]:
        retriever.retrieve(q, cfg.retriever.k)
    timed = questions[: len(questions) - warmup]
    ms = []
    for q in timed:
        start = time.perf_counter()
        retriever.retrieve(q, cfg.retriever.k)
        ms.append((time.perf_counter() - start) * 1000)
    return {
        "setup": describe(cfg),
        "collection": cfg.collection,
        "n": len(ms),
        "p50_ms": round(percentile(ms, 50), 1),
        "p95_ms": round(percentile(ms, 95), 1),
        "max_ms": round(max(ms), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="latency config, e.g. configs/latency/*.yaml")
    parser.add_argument("--out-root", type=Path, default=Path("evals/results/latency"))
    args = parser.parse_args()

    spec = yaml.safe_load(args.config.read_text())
    base = load_with_base(args.config.parent / spec["base_config"])
    base_cfg = ExperimentConfig.model_validate(base)
    split = spec["split"]
    questions = [
        q.question
        for q in load_split(base_cfg.eval.evalset_dir / f"{split}.jsonl")[: spec["questions"]]
    ]

    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, override in spec["variants"].items():
            cfg = ExperimentConfig.model_validate(deep_merge(base, override or {}))
            variant_tmp = Path(tmp) / name
            variant_tmp.mkdir()
            results[name] = measure(cfg, questions, spec["warmup"], variant_tmp)
            print(f"{name}: {results[name]}", flush=True)

    created = datetime.now(UTC)
    report = {
        "split": split,
        "created_utc": created.isoformat(timespec="seconds"),
        "config": spec,
        "variants": results,
    }
    lines = [
        f"# Cold retrieval latency · {split} · {results[next(iter(results))]['n']} queries",
        "",
        "| variant | setup | p50 ms | p95 ms | max ms |",
        "|---|---|---|---|---|",
    ] + [
        f"| {n} | {r['setup']} | {r['p50_ms']} | {r['p95_ms']} | {r['max_ms']} |"
        for n, r in results.items()
    ]
    args.out_root.mkdir(parents=True, exist_ok=True)
    stem = args.out_root / f"{split}-latency-{created:%Y%m%dT%H%M%SZ}"
    stem.with_suffix(".json").write_text(json.dumps(report, indent=2))
    stem.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

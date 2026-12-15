"""Chunk, embed and load a corpus into Qdrant for an experiment config.

Pass 1 chunks every document into data/chunks/<collection>.jsonl and measures the average chunk
length in BM25 tokens. Pass 2 embeds (from the disk cache when possible), computes BM25 sparse
weights and upserts both vectors. Point IDs are stable, so re-running overwrites.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from qdrant_client import QdrantClient

from entsearch.config import ExperimentConfig
from entsearch.index.embed import Embedder
from entsearch.index.qdrant_store import create_collection, upsert_chunks
from entsearch.index.sparse import doc_vector, tokenize
from entsearch.ingest.chunkers import CHUNKERS
from entsearch.ingest.corpus import load_paths
from entsearch.ingest.loaders import iter_documents
from entsearch.models import Chunk


def chunk_corpus(cfg: ExperimentConfig, embedder: Embedder, out: Path) -> tuple[int, float]:
    """Pass 1: write chunks; return (chunk count, mean BM25 tokens per chunk)."""
    corpus = cfg.corpus
    paths = load_paths(Path("data/corpora") / corpus.name / "paths.txt")
    n = total_tokens = 0
    with out.open("w") as fh:
        chunker = CHUNKERS[cfg.chunker.strategy]
        ch = cfg.chunker
        for doc in iter_documents(corpus.release_zip, paths):
            for chunk in chunker(doc, embedder.token_offsets, ch.size, ch.overlap, ch.header):
                fh.write(chunk.model_dump_json() + "\n")
                total_tokens += len(tokenize(chunk.search_text))
                n += 1
    return n, total_tokens / n


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--batch", type=int, default=2048, help="chunks per embed+upsert step")
    parser.add_argument("--recreate", action="store_true", help="drop the collection first")
    args = parser.parse_args()

    cfg = ExperimentConfig.from_yaml(args.config)
    embedder = Embedder(cfg.embedder)
    client = QdrantClient(url=cfg.qdrant_url, timeout=120)
    create_collection(
        client, cfg.collection, embedder.dim, recreate=args.recreate, on_disk=cfg.index.on_disk
    )

    out = Path("data/chunks") / f"{cfg.collection}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    n_chunks, avgdl = chunk_corpus(cfg, embedder, out)
    stats = {"chunks": n_chunks, "bm25_avgdl": avgdl, **cfg.sparse.model_dump()}
    out.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2))
    print(f"pass 1: {n_chunks} chunks, avgdl {avgdl:.1f}, {time.perf_counter() - t0:.0f}s")

    done = 0
    batch: list[Chunk] = []

    def flush() -> None:
        nonlocal done
        dense = embedder.embed_passages([c.search_text for c in batch])
        sparse = [
            doc_vector(tokenize(c.search_text), avgdl, cfg.sparse.k1, cfg.sparse.b) for c in batch
        ]
        upsert_chunks(client, cfg.collection, batch, dense, sparse)
        done += len(batch)
        batch.clear()
        elapsed = time.perf_counter() - t0
        print(f"{done:>7}/{n_chunks} chunks  {elapsed / 60:5.1f} min", flush=True)

    with out.open() as fh:
        for line in fh:
            batch.append(Chunk.model_validate_json(line))
            if len(batch) >= args.batch:
                flush()
    if batch:
        flush()
    count = client.count(cfg.collection, exact=True).count
    print(f"done: {n_chunks} chunks, {count} points in Qdrant")


if __name__ == "__main__":
    main()

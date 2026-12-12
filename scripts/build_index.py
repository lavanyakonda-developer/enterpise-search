"""Chunk, embed and load a corpus into Qdrant for an experiment config.

Writes the chunks to data/chunks/<collection>.jsonl and upserts vectors into the Qdrant
collection <corpus>__<chunker>__<embedder>. Safe to re-run: embeddings come from the disk cache
and point IDs are stable, so an interrupted build resumes where it stopped.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from qdrant_client import QdrantClient

from entsearch.config import ExperimentConfig
from entsearch.index.embed import Embedder
from entsearch.index.qdrant_store import ensure_collection, upsert_chunks
from entsearch.ingest.chunkers import fixed_size_chunks
from entsearch.ingest.corpus import load_paths
from entsearch.ingest.loaders import iter_documents
from entsearch.models import Chunk


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--batch", type=int, default=2048, help="chunks per embed+upsert step")
    args = parser.parse_args()

    cfg = ExperimentConfig.from_yaml(args.config)
    corpus = cfg.corpus
    paths = load_paths(Path("data/corpora") / corpus.name / "paths.txt")
    embedder = Embedder(cfg.embedder)
    client = QdrantClient(url=cfg.qdrant_url, timeout=120)
    ensure_collection(client, cfg.collection, embedder.dim)

    chunks_out = Path("data/chunks") / f"{cfg.collection}.jsonl"
    chunks_out.parent.mkdir(parents=True, exist_ok=True)
    print(f"collection {cfg.collection}: {len(paths)} docs")

    start = time.perf_counter()
    done_docs = done_chunks = 0
    pending: list[Chunk] = []

    def flush() -> None:
        nonlocal done_chunks
        vectors = embedder.embed_passages([c.text for c in pending])
        upsert_chunks(client, cfg.collection, pending, vectors)
        with chunks_out.open("a") as fh:
            fh.writelines(c.model_dump_json() + "\n" for c in pending)
        done_chunks += len(pending)
        pending.clear()
        elapsed = time.perf_counter() - start
        rate = done_docs / elapsed
        eta = (len(paths) - done_docs) / rate / 60 if rate else 0
        print(
            f"{done_docs:>6}/{len(paths)} docs  {done_chunks:>7} chunks  "
            f"{elapsed / 60:5.1f} min  eta {eta:5.1f} min",
            flush=True,
        )

    chunks_out.write_text("")
    for doc in iter_documents(corpus.release_zip, paths):
        pending.extend(
            fixed_size_chunks(doc, embedder.token_offsets, cfg.chunker.size, cfg.chunker.overlap)
        )
        done_docs += 1
        if len(pending) >= args.batch:
            flush()
    if pending:
        flush()
    count = client.count(cfg.collection, exact=True).count
    print(f"done: {done_chunks} chunks written, {count} points in Qdrant")


if __name__ == "__main__":
    main()

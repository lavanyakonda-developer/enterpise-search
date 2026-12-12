"""Qdrant collection setup, chunk upserts and dense search."""

from __future__ import annotations

import uuid

import numpy as np
from qdrant_client import QdrantClient, models

from entsearch.models import Chunk


def point_id(chunk_id: str) -> str:
    """Stable UUID per chunk, so re-running an index build overwrites instead of duplicating."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def ensure_collection(client: QdrantClient, name: str, dim: int) -> None:
    if client.collection_exists(name):
        return
    client.create_collection(
        name, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE)
    )
    for field in ("source", "doc_id"):
        client.create_payload_index(name, field, models.PayloadSchemaType.KEYWORD)


def upsert_chunks(
    client: QdrantClient, name: str, chunks: list[Chunk], vectors: np.ndarray, batch: int = 256
) -> None:
    """Upsert in batches: Qdrant rejects JSON request bodies over 32 MB."""
    points = [
        models.PointStruct(id=point_id(c.chunk_id), vector=v.tolist(), payload=c.model_dump())
        for c, v in zip(chunks, vectors, strict=True)
    ]
    for i in range(0, len(points), batch):
        client.upsert(name, points=points[i : i + batch], wait=False)


def dense_search(
    client: QdrantClient, name: str, vector: np.ndarray, k: int
) -> list[tuple[Chunk, float]]:
    hits = client.query_points(name, query=vector.tolist(), limit=k, with_payload=True).points
    return [(Chunk.model_validate(h.payload), h.score) for h in hits]


def dense_search_docs(
    client: QdrantClient, name: str, vector: np.ndarray, k: int
) -> list[tuple[Chunk, float]]:
    """Top k distinct documents, each represented by its best-scoring chunk."""
    groups = client.query_points_groups(
        name, query=vector.tolist(), group_by="doc_id", limit=k, group_size=1, with_payload=True
    ).groups
    return [(Chunk.model_validate(g.hits[0].payload), g.hits[0].score) for g in groups]

"""Qdrant collection with two named vectors per chunk: dense embeddings and BM25 sparse weights."""

from __future__ import annotations

import uuid
from typing import Literal

import numpy as np
from qdrant_client import QdrantClient, models

from entsearch.models import Chunk

DENSE = "dense"
SPARSE = "bm25"
Vector = np.ndarray | tuple[list[int], list[float]]


def point_id(chunk_id: str) -> str:
    """Stable UUID per chunk, so re-running an index build overwrites instead of duplicating."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def create_collection(
    client: QdrantClient, name: str, dim: int, recreate: bool = False, on_disk: bool = False
) -> None:
    if client.collection_exists(name):
        if not recreate:
            return
        client.delete_collection(name)
    client.create_collection(
        name,
        vectors_config={
            DENSE: models.VectorParams(size=dim, distance=models.Distance.COSINE, on_disk=on_disk)
        },
        sparse_vectors_config={
            SPARSE: models.SparseVectorParams(
                modifier=models.Modifier.IDF, index=models.SparseIndexParams(on_disk=on_disk)
            )
        },
        on_disk_payload=on_disk,
    )
    for field in ("source", "doc_id"):
        client.create_payload_index(name, field, models.PayloadSchemaType.KEYWORD)


def upsert_chunks(
    client: QdrantClient,
    name: str,
    chunks: list[Chunk],
    dense: np.ndarray,
    sparse: list[tuple[list[int], list[float]]],
    batch: int = 256,
) -> None:
    """Upsert in batches: Qdrant rejects JSON request bodies over 32 MB."""
    points = [
        models.PointStruct(
            id=point_id(c.chunk_id),
            vector={DENSE: d.tolist(), SPARSE: models.SparseVector(indices=s[0], values=s[1])},
            payload=c.model_dump(),
        )
        for c, d, s in zip(chunks, dense, sparse, strict=True)
    ]
    for i in range(0, len(points), batch):
        client.upsert(name, points=points[i : i + batch], wait=False)


def _query(vector: Vector, using: str):
    if using == DENSE:
        return vector.tolist()
    indices, values = vector
    return models.SparseVector(indices=indices, values=values)


def search(
    client: QdrantClient,
    name: str,
    using: Literal["dense", "bm25"],
    vector: Vector,
    k: int,
    distinct_docs: bool = False,
    params: models.SearchParams | None = None,
) -> list[tuple[Chunk, float]]:
    """Top k chunks, or with distinct_docs the top k documents (best chunk each)."""
    query = _query(vector, using)
    if distinct_docs:
        groups = client.query_points_groups(
            name,
            query=query,
            using=using,
            group_by="doc_id",
            limit=k,
            group_size=1,
            with_payload=True,
            search_params=params,
        ).groups
        hits = [g.hits[0] for g in groups]
    else:
        hits = client.query_points(
            name, query=query, using=using, limit=k, with_payload=True, search_params=params
        ).points
    return [(Chunk.model_validate(h.payload), h.score) for h in hits]

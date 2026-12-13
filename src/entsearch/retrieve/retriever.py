"""Dense, BM25 and hybrid (RRF) retrieval behind one interface."""

from __future__ import annotations

from qdrant_client import QdrantClient, models

from entsearch.config import ExperimentConfig
from entsearch.index.embed import Embedder
from entsearch.index.qdrant_store import DENSE, SPARSE, search
from entsearch.index.sparse import query_vector, tokenize
from entsearch.models import RetrievedChunk
from entsearch.retrieve.fusion import rrf


class Retriever:
    def __init__(self, config: ExperimentConfig, embedder: Embedder, client: QdrantClient):
        self.config = config
        self.embedder = embedder
        self.client = client

    def _dense(self, question: str, k: int, distinct_docs: bool):
        rc = self.config.retriever
        params = models.SearchParams(exact=rc.dense_exact, hnsw_ef=rc.hnsw_ef)
        vector = self.embedder.embed_query(question)
        return search(self.client, self.config.collection, DENSE, vector, k, distinct_docs, params)

    def _bm25(self, question: str, k: int, distinct_docs: bool):
        vector = query_vector(tokenize(question))
        if not vector[0]:
            return []
        return search(self.client, self.config.collection, SPARSE, vector, k, distinct_docs)

    def retrieve(self, question: str, k: int, distinct_docs: bool = False) -> list[RetrievedChunk]:
        """Top k chunks; with distinct_docs, top k documents represented by their best chunk."""
        rc = self.config.retriever
        if rc.mode in ("dense", "bm25"):
            fn = self._dense if rc.mode == "dense" else self._bm25
            hits = fn(question, k, distinct_docs)
            return [
                RetrievedChunk(chunk=c, score=s, rank=i, retriever=rc.mode)
                for i, (c, s) in enumerate(hits, 1)
            ]
        depth = max(rc.candidates, k)
        lists = [
            self._dense(question, depth, distinct_docs),
            self._bm25(question, depth, distinct_docs),
        ]
        by_key = {}
        rankings = []
        for hits in lists:
            keys = []
            for chunk, _ in hits:
                key = chunk.doc_id if distinct_docs else chunk.chunk_id
                by_key.setdefault(key, chunk)
                keys.append(key)
            rankings.append(keys)
        fused = rrf(rankings, k=rc.rrf_k)[:k]
        return [
            RetrievedChunk(chunk=by_key[key], score=score, rank=i, retriever="hybrid_rrf")
            for i, (key, score) in enumerate(fused, 1)
        ]

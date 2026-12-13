"""Dense, BM25 and hybrid (RRF) retrieval behind one interface."""

from __future__ import annotations

from qdrant_client import QdrantClient, models

from entsearch.config import ExperimentConfig
from entsearch.index.embed import Embedder
from entsearch.index.qdrant_store import DENSE, SPARSE, search
from entsearch.index.sparse import query_vector, tokenize
from entsearch.models import RetrievedChunk
from entsearch.retrieve.fusion import rrf
from entsearch.retrieve.rerank import Reranker


class Retriever:
    def __init__(self, config: ExperimentConfig, embedder: Embedder, client: QdrantClient):
        self.config = config
        self.embedder = embedder
        self.client = client
        rr = config.retriever.rerank
        self.reranker = Reranker(rr.model, rr.device, rr.batch_size) if rr else None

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

    def _fused(self, question: str, depth: int, distinct_docs: bool) -> list[RetrievedChunk]:
        """Hybrid: dense and BM25 lists to `depth`, merged with RRF."""
        rc = self.config.retriever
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
        return [
            RetrievedChunk(chunk=by_key[key], score=score, rank=i, retriever="hybrid_rrf")
            for i, (key, score) in enumerate(rrf(rankings, k=rc.rrf_k), 1)
        ]

    def _first_stage(self, question: str, k: int, distinct_docs: bool) -> list[RetrievedChunk]:
        rc = self.config.retriever
        if rc.mode == "hybrid":
            return self._fused(question, max(rc.candidates, k), distinct_docs)[:k]
        fn = self._dense if rc.mode == "dense" else self._bm25
        return [
            RetrievedChunk(chunk=c, score=s, rank=i, retriever=rc.mode)
            for i, (c, s) in enumerate(fn(question, k, distinct_docs), 1)
        ]

    def retrieve(self, question: str, k: int, distinct_docs: bool = False) -> list[RetrievedChunk]:
        """Top k chunks; with distinct_docs, top k documents represented by their best chunk."""
        rr = self.config.retriever.rerank
        if self.reranker is None or rr is None:
            return self._first_stage(question, k, distinct_docs)
        # Rerank chunks (the cross-encoder reads passages), then dedupe to documents if asked.
        pool = self._first_stage(question, max(rr.depth, k), distinct_docs=False)
        scores = self.reranker.scores(question, [rc.chunk for rc in pool])
        order = [rc for _, rc in sorted(zip(scores, pool, strict=True), key=lambda x: -x[0])]
        scored = dict(zip((rc.chunk.chunk_id for rc in pool), scores, strict=True))
        if distinct_docs:
            seen: set[str] = set()
            order = [
                rc for rc in order if not (rc.chunk.doc_id in seen or seen.add(rc.chunk.doc_id))
            ]
        return [
            RetrievedChunk(
                chunk=rc.chunk,
                score=scored[rc.chunk.chunk_id],
                rank=i,
                retriever=f"{rc.retriever}+rerank",
            )
            for i, rc in enumerate(order[:k], 1)
        ]

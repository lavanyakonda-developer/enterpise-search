"""Dense, BM25 and hybrid (RRF) retrieval behind one interface."""

from __future__ import annotations

from typing import Literal

from qdrant_client import QdrantClient, models

from entsearch.config import ExperimentConfig
from entsearch.index.embed import Embedder
from entsearch.index.qdrant_store import DENSE, SPARSE, search
from entsearch.index.sparse import query_vector, tokenize
from entsearch.models import RetrievedChunk
from entsearch.retrieve.fusion import rrf
from entsearch.retrieve.rerank import Reranker
from entsearch.tracing import Attr, Kind, set_documents, span

Mode = Literal["dense", "bm25", "hybrid"]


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
        with span(
            "embed_query", Kind.EMBEDDING, **{Attr.EMBEDDING_MODEL_NAME: self.embedder.config.model}
        ):
            vector = self.embedder.embed_query(question)
        with span(
            "dense_search", Kind.RETRIEVER, **{"retrieval.k": k, "retrieval.exact": rc.dense_exact}
        ):
            return search(
                self.client, self.config.collection, DENSE, vector, k, distinct_docs, params
            )

    def _bm25(self, question: str, k: int, distinct_docs: bool):
        with span("bm25_search", Kind.RETRIEVER, **{"retrieval.k": k}):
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
        with span("rrf_fuse", Kind.CHAIN, **{"rrf.k": rc.rrf_k}):
            return [
                RetrievedChunk(chunk=by_key[key], score=score, rank=i, retriever="hybrid_rrf")
                for i, (key, score) in enumerate(rrf(rankings, k=rc.rrf_k), 1)
            ]

    def _first_stage(
        self, question: str, k: int, distinct_docs: bool, mode: Mode
    ) -> list[RetrievedChunk]:
        rc = self.config.retriever
        if mode == "hybrid":
            return self._fused(question, max(rc.candidates, k), distinct_docs)[:k]
        fn = self._dense if mode == "dense" else self._bm25
        return [
            RetrievedChunk(chunk=c, score=s, rank=i, retriever=mode)
            for i, (c, s) in enumerate(fn(question, k, distinct_docs), 1)
        ]

    def retrieve(
        self,
        question: str,
        k: int,
        distinct_docs: bool = False,
        mode: Mode | None = None,
        rerank: bool = True,
    ) -> list[RetrievedChunk]:
        """Top k chunks; with distinct_docs, top k documents represented by their best chunk.

        `mode` and `rerank` override the config for one call (the UI's retriever toggle).
        """
        mode = mode or self.config.retriever.mode
        rerank = rerank and self.reranker is not None and self.config.retriever.rerank is not None
        with span(
            "retrieve",
            Kind.RETRIEVER,
            **{Attr.INPUT_VALUE: question, "retrieval.mode": mode, "retrieval.rerank": rerank},
        ) as s:
            hits = self._retrieve(question, k, distinct_docs, mode, rerank)
            set_documents(s, Attr.RETRIEVAL_DOCUMENTS, hits)
        return hits

    def _retrieve(
        self, question: str, k: int, distinct_docs: bool, mode: Mode, rerank: bool
    ) -> list[RetrievedChunk]:
        rr = self.config.retriever.rerank
        if not rerank or self.reranker is None or rr is None:
            return self._first_stage(question, k, distinct_docs, mode)
        # Rerank chunks (the cross-encoder reads passages), then dedupe to documents if asked.
        pool = self._first_stage(question, max(rr.depth, k), distinct_docs=False, mode=mode)
        with span(
            "rerank",
            Kind.RERANKER,
            **{"reranker.model_name": rr.model, "reranker.top_k": k, "reranker.depth": len(pool)},
        ):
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

import type { Mode } from "./api";

// The retriever toggle: each option overrides the configured first stage and reranking.
export interface RetrieverOption {
  id: string;
  label: string;
  mode: Mode;
  rerank: boolean;
}

export const RETRIEVERS: RetrieverOption[] = [
  { id: "hybrid_rerank", label: "Hybrid + rerank", mode: "hybrid", rerank: true },
  { id: "hybrid", label: "Hybrid", mode: "hybrid", rerank: false },
  { id: "bm25", label: "BM25", mode: "bm25", rerank: false },
  { id: "dense", label: "Dense", mode: "dense", rerank: false },
];

export const sourceLabel = (source: string, title?: string) =>
  title ? `${source} · ${title}` : source;

# Experiments · dev

| experiment | setup | recall@5 | recall@10 | recall@20 | mrr | ndcg@10 | correctness | completeness | benchmark_score | faithfulness | answer_ms_p50 | prompt_tokens_mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e0_baseline † | fixed · bge-base · dense · k=5 | 0.572 | 0.640 | 0.711 | 0.558 | 0.544 | 0.275 | 0.259 | 0.218 | 0.862 | 14533.400 | 2387.245 |
| e1_bm25 | fixed · bge-base · bm25 · k=5 | 0.800 | 0.846 | 0.882 | 0.780 | 0.777 | – | – | – | – | – | – |
| e2a_fixed_header | fixed+header · bge-base · hybrid exact · rerank bge-reranker-v2-m3 @40 · k=5 | 0.886 | 0.918 | 0.934 | 0.865 | 0.861 | 0.627 | 0.544 | 0.489 | 0.946 | 14524.100 | 2308.255 |
| e2b_structured_header | structured+header · bge-base · hybrid exact · rerank bge-reranker-v2-m3 @40 · k=5 | 0.892 | 0.936 | 0.951 | 0.872 | 0.867 | 0.598 | 0.549 | 0.470 | 0.934 | 15072.000 | 2075.235 |
| e2c_structured_k8 | structured+header · bge-base · hybrid exact · rerank bge-reranker-v2-m3 @40 · k=8 | 0.892 | 0.936 | 0.951 | 0.872 | 0.867 | 0.578 | 0.550 | 0.477 | 0.919 | 18710.800 | 3305.343 |
| e3_hybrid_rrf | fixed · bge-base · hybrid exact · k=5 | 0.778 | 0.854 | 0.907 | 0.714 | 0.732 | – | – | – | – | – | – |
| e4_hybrid_rerank | fixed · bge-base · hybrid exact · rerank bge-reranker-v2-m3 @40 · k=5 | 0.854 | 0.870 | 0.903 | 0.847 | 0.830 | – | – | – | – | – | – |
| e4b_rerank_depth20 | fixed · bge-base · hybrid exact · rerank bge-reranker-v2-m3 @20 · k=5 | 0.836 | 0.856 | 0.882 | 0.840 | 0.821 | – | – | – | – | – | – |
| e5_bge_small | structured+header · bge-small · hybrid exact · rerank bge-reranker-v2-m3 @40 · k=5 | 0.872 | 0.908 | 0.937 | 0.852 | 0.843 | – | – | – | – | – | – |

answer_ms_p50: generation latency from the latest run with uncached answers; it excludes cold reranking (see below).

† e0_baseline: generation columns come from a full run whose retrieval setup differs from the retrieval-only run; rerun the full eval to align them.

## Cold retrieval latency · dev · 27 queries

| variant | setup | p50 ms | p95 ms | max ms |
|---|---|---|---|---|
| dense | dense · bge-base | 31.7 | 153.5 | 156.0 |
| bm25 | bm25 · bge-base | 3.7 | 5.1 | 5.1 |
| hybrid_rrf | hybrid · bge-base | 38.1 | 41.5 | 42.1 |
| hybrid_rerank20 | hybrid + rerank@20 · bge-base | 1893.4 | 2029.8 | 2077.5 |
| hybrid_rerank40 | hybrid + rerank@40 · bge-base | 3667.4 | 3833.4 | 3942.7 |
| hybrid_rerank40_bge_small | hybrid + rerank@40 · bge-small | 3683.2 | 3923.5 | 3989.8 |

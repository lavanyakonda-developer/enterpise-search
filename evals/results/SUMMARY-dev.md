# Experiments · dev

| experiment | setup | recall@5 | recall@10 | recall@20 | mrr | ndcg@10 | retrieve_ms_p50 | correctness | completeness | benchmark_score | faithfulness | answer_ms_p50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e0_baseline † | fixed · bge-base · dense | 0.572 | 0.640 | 0.711 | 0.558 | 0.544 | 22.300 | 0.275 | 0.259 | 0.218 | 0.862 | 14533.400 |
| e1_bm25 | fixed · bge-base · bm25 | 0.800 | 0.846 | 0.882 | 0.780 | 0.777 | 6.400 | – | – | – | – | – |
| e2a_fixed_header | fixed+header · bge-base · hybrid exact · rerank bge-reranker-v2-m3 @40 | 0.886 | 0.918 | 0.934 | 0.865 | 0.861 | 4087.400 | – | – | – | – | – |
| e2b_structured_header | structured+header · bge-base · hybrid exact · rerank bge-reranker-v2-m3 @40 | 0.892 | 0.936 | 0.951 | 0.872 | 0.867 | 3599.100 | – | – | – | – | – |
| e3_hybrid_rrf | fixed · bge-base · hybrid exact | 0.778 | 0.854 | 0.907 | 0.714 | 0.732 | 38.700 | – | – | – | – | – |
| e4_hybrid_rerank | fixed · bge-base · hybrid exact · rerank bge-reranker-v2-m3 @40 | 0.854 | 0.870 | 0.903 | 0.847 | 0.830 | 3663.100 | – | – | – | – | – |
| e4b_rerank_depth20 | fixed · bge-base · hybrid exact · rerank bge-reranker-v2-m3 @20 | 0.836 | 0.856 | 0.882 | 0.840 | 0.821 | 24.400 | – | – | – | – | – |
| e5_bge_small | structured+header · bge-small · hybrid exact · rerank bge-reranker-v2-m3 @40 | 0.872 | 0.908 | 0.937 | 0.852 | 0.843 | 1420.000 | – | – | – | – | – |

† e0_baseline: generation columns come from an earlier full run whose config differs from the retrieval run; rerun `make eval` to align them.

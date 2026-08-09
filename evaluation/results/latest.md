# Retrieval Evaluation

Small-corpus measurements for regression and comparison; these results do not establish general retrieval quality.

- Model: `qwen3-embedding:0.6b`
- Provider: `ollama`
- Corpus SHA-256: `9570d67883551110e26a307f64844e0206c26418e41919ef9e63131b2f5235f5`
- Queries: 18
- Top K: 3

| Mode | Hit Rate@K | Recall@K | MRR | Mean ms | P95 ms |
|---|---:|---:|---:|---:|---:|
| dense | 1.000 | 0.972 | 0.972 | 73.2 | 79.2 |
| hybrid | 1.000 | 0.972 | 1.000 | 76.1 | 81.4 |

## Limitations

- The corpus is intentionally small and synthetic.
- Relevance labels are source-level, not graded passage judgments.
- Latency includes query embedding and local retrieval but not answer generation.
- Compare modes within this run; do not compare timings across different hardware.

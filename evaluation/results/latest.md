# Retrieval Evaluation

> This file is the dense and hybrid synthetic run recorded on 26 July 2026; "latest" refers to that
> harness, not to the newest result. Newer lexical runs are in `lexical-2026-11-02.md` and
> `beir-scifact-lexical-2026-11-02.md` in this folder. (Note added 14 November 2026; the numbers below
> were not rerun.)

Small-corpus measurements for regression and comparison; these results do not establish general retrieval quality.

- Model: `qwen3-embedding:0.6b`
- Provider: `ollama`
- Recorded run: 2026-07-26T19:28:42.198575+00:00
- Corpus SHA-256: `9570d67883551110e26a307f64844e0206c26418e41919ef9e63131b2f5235f5`
- Queries: 18
- Top K: 3

| Mode | Hit Rate@K | Recall@K | MRR | Mean ms | P50 ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|
| dense | 1.000 | 0.972 | 0.972 | 73.2 | 73.4 | 79.2 |
| hybrid | 1.000 | 0.972 | 1.000 | 76.1 | 77.8 | 81.4 |

## Limitations

- The corpus is intentionally small and synthetic.
- Relevance labels are source-level, not graded passage judgments.
- Latency includes query embedding and local retrieval but not answer generation.
- Compare modes within this run; do not compare timings across different hardware.

# Model-free lexical retrieval evaluation

Public BEIR SciFact test document-relevance evaluation; custom passage-ranking pipeline.

- Corpus: **5183 files / 9197 passages**.
- Queries: **300** (300 answerable; 0 deliberately unanswered).
- Top k: **3 passages**; warm repeats: **3**; seed: 101.
- Models: none. Network: none. SQLite: 3.45.1.
- Execution failures: **1**; failed answerable cases count as retrieval misses.
- Index build: 1892.872 ms.

| Hit Rate@k | Recall@k | MRR | No-answer false-hit rate |
|---:|---:|---:|---:|
| 0.683 | 0.667 | 0.610 | not measured |

| Search timing | P50 ms | P95 ms | Mean ms |
|---|---:|---:|---:|
| First pass after reopen | 5.308 | 10.219 | 5.179 |
| Repeated warm queries | 5.232 | 9.949 | 5.211 |

Recall/Hit Rate/MRR include answerable queries only. No-answer cases are
scored separately: a false hit means a passage was returned for a question
the fixture cannot answer. It is not a generated false answer.

No-answer rates exclude execution failures, which are recorded separately.

## Subgroups

| Category | Queries | Recall@k | No-answer false-hit rate |
|---|---:|---:|---:|
| public-test-qrels | 300 | 0.667 | — |

## Interpretation and limits

All 897 returned first-pass passages matched their exact file digest, character span and line locators.
Keyword ranking does not understand truth, obsolete policy, negation or
whether a matching passage contains the requested answer.
This public split contains no explicit no-answer cases; use the controlled fixture to inspect abstention failures.
No generated answer, model-backed RAG quality or general benchmark
performance across arbitrary domains is established here.
Public document-relevance labels are evaluated at the returned passage positions;
multiple passages from one document can occupy the result slots.
No private documents were used.

Fresh SQLite connection after indexing; OS caches not cleared.
LexicalIndex.search with the unchanged input query, including input validation; excludes quote validation, rendering and generation.
Only timings within this run share conditions; compare no speedup with
the historical model-backed dense/hybrid report.

Corpus SHA-256: `05b41cc18bf65615168d1f2fa989d27c0d34faac3ad14f4c837779010a247f6e`.
Query SHA-256: `7faba8e62f3c3127cd587cada696dfea620b2f444ffd2962549c372bd47a9d64`.
Search code SHA-256: `a58985463ed661cebe5579657576fdb3f4d32ee1ba278a202a0949a457ce3ed8`.

## Public-data attribution

Dataset: [BEIR SciFact](https://github.com/beir-cellar/beir), split `test`.
Archive SHA-256: `536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165`.
SciFact: Wadden et al., *Fact or Fiction: Verifying Scientific Claims* (2020).
BEIR: Thakur et al., *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models* (2021).
Original [claims/abstract licensing](https://github.com/allenai/scifact/blob/master/LICENSE.md): CC BY 4.0 for claims/evidence annotations; ODC-By 1.0 for abstracts.
Corpus text, claims and quotations are not redistributed in this report.
This custom FTS5/chunking/query-validation run is not the standard BEIR
document-ranking pipeline and must not be presented as a leaderboard score.

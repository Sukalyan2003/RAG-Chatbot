# RAG (final chatbot): how it works

What exists, and what to be careful with. Plans are in `ROADMAP.md`; history is in Git. Updated 25 December 2026.

## Map

| Part | File |
|---|---|
| Web page, JSON API, question queue, source links | `src/web/server.py`, `src/web/static/` |
| Safe Markdown, formulas, citations, paragraph splitting | `src/web/render.py` |
| Answering: search, prompt, streaming, sources | `src/core/final_rag_system.py` |
| Which passages a question needs; follow-ups | `src/core/question_scope.py` |
| Table order, number check, citation pages | `src/core/answer_checks.py` |
| Reading files and splitting them | `src/core/document_processor.py` |
| Embeddings, hybrid search, optional reranker | `src/core/embedding_manager.py`, `bm25_index.py`, `vector_store.py` |
| Ollama client | `src/core/llm_interface.py` |
| Quotes (no model, SQLite FTS5) | `src/core/lexical_search.py` |
| MCP server for agents (stdio) | `src/mcp/mcp_server.py`, `launch_mcp_server.py` |

## Decisions and their evidence

- **The model writes, code decides.** The 4B model called .602 better than .603 and .959 higher than .990 while
  copying the numbers correctly, so order is calculated before and after it writes.
- **Overlap is in characters.** It was once 200 words: 883 near-copies for three papers, now 85 passages.
- **Four passages plus the best one's two neighbours for a narrow question.** This includes the right passage for
  15 of 16 test questions; the top 5 gave 13 and the top 8 gave 14 with half as much text again. The GPU reads only
  about 175 tokens a second. The rule was chosen on those same 16 questions, so expect less elsewhere.
- **Follow-ups keep earlier passages in front**, and passages come before the conversation in the prompt.
- **Context window 8192**, the same as NewsTrellis, so switching apps does not reload the model. 100% GPU at 3.0 GB.
- **Questions are embedded on the CPU** so the answer model stays on the 4 GB GPU; indexing uses the GPU.
- **FAISS flat index with SQLite** holding text and vectors: exact search, recovery, and a reset with backup when
  the embedding model changes. Capped at 100,000 vectors, one writer.
- **Reranker off:** its gain was never measured.

## Careful with

- `vector_store.py`: the order of transaction, FAISS update and atomic replace. Unit tests do not prove crash safety.
- The default `config/config.json` has its own, empty index. The owner's documents are under
  `RAG_CONFIG_PATH` can select a separate local config and index for review.
- `requirements.txt` is pinned to the versions the tests ran with. Run them again after changing one.
- Hybrid search has no "nothing fits" threshold; the prompt handles off-topic questions.
- `/source` serves only files that are in the index, and never as HTML. Keep it that way.
- `scripts/eval_retrieval.py` overwrites the committed results by default.
- `scripts/migrate_pickle_to_faiss.py` unpickles: trusted files only.
- `temp_uploads/`, `data/` and logs hold the owner's documents. Never commit them.

## Check

`python -m pytest -q` (offline, fake models). For a live check run the page and ask the questions in
`ROADMAP.md`; compare answers with the papers, not with an earlier answer.

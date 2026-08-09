# 60–90 Second Demo

Use only the checked-in synthetic evaluation material or another public,
non-sensitive document.

## Preparation

```bash
python health_check.py
streamlit run src/ui/streamlit_app_mcp.py
```

Open `http://localhost:8501`.

For the release evidence, use the MCP-backed UI, verify that tokens appear
progressively, and save the completed answered-query screenshot as
`docs/assets/chat-demo.png`. Do not use private documents from
`data/documents/uploads/`; use synthetic/public material only.

## Script

1. **Show the system (10 seconds).** Point to the local Ollama model, the empty
   document count, and the role/MCP controls. State that prompts and documents
   stay local.
2. **Ingest (15 seconds).** Upload a short public Markdown or text document.
   Show the progress stages and the resulting source/chunk count.
3. **Ask (20 seconds).** Ask one semantic question whose wording differs from
   the document. Show the streamed answer and its source attribution.
4. **Explain retrieval (15 seconds).** State that FAISS dense search and BM25
   lexical search are fused with RRF, while SQLite persists metadata and
   recovery vectors.
5. **Show evidence (15 seconds).** Open `evaluation/results/latest.md`: on the
   fixed 18-query corpus, dense and hybrid both reached Hit Rate@3 1.000 and
   Recall@3 0.972; hybrid improved MRR from 0.972 to 1.000.
6. **Close honestly (10 seconds).** Mention the current source-level citation
   and in-memory conversation limitations, then point to the tests and CI badge.

## Reproduction commands

```bash
python -m pytest -q
python scripts/eval_retrieval.py
```

Do not quote the measured numbers after changing the corpus, golden labels,
embedding model, or retrieval configuration without regenerating the report.

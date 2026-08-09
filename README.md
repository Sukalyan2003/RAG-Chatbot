# Final RAG Chatbot

[![CI](https://github.com/Sukalyan2003/RAG-Chatbot/actions/workflows/ci.yml/badge.svg)](https://github.com/Sukalyan2003/RAG-Chatbot/actions/workflows/ci.yml)

A local-first Retrieval-Augmented Generation chatbot with Ollama, hybrid dense/BM25 search, role-aware behavior, a Streamlit UI, and a JSON-RPC Model Context Protocol (MCP) interface.

## Highlights

- Ingests PDF, DOCX, TXT, Markdown, JSON, CSV, directories, and web pages.
- Combines dense embeddings and BM25 results with reciprocal rank fusion.
- Persists dense vectors in FAISS with SQLite-backed metadata and recovery.
- Uses RRF order by default; an optional CPU cross-encoder can rerank fused candidates.
- Runs against local Ollama chat and embedding models by default.
- Exposes chat, document, search, statistics, and vector-store management over MCP.
- Includes direct and MCP-backed Streamlit interfaces plus CLI and Python APIs.
- Keeps generated documents, vector-store files, exports, logs, and caches out of Git.

## How It Works

```mermaid
flowchart LR
    Source[Files, folders, or URLs] --> Parse[Parse and chunk]
    Parse --> Embed[Ollama embeddings]
    Parse --> BM25[BM25 index]
    Embed --> Store[(FAISS + SQLite vector store)]
    Query[User query] --> Analyze[Validate and analyze]
    Analyze --> Dense[Dense retrieval]
    Analyze --> Sparse[BM25 retrieval]
    Store --> Dense
    BM25 --> Sparse
    Dense --> RRF[Reciprocal rank fusion]
    Sparse --> RRF
    RRF --> Prompt[Context and role prompt]
    RRF -. Optional .-> Rerank[Cross-encoder reranker]
    Rerank --> Prompt
    Prompt --> LLM[Ollama chat model]
    LLM --> Answer[Answer with sources]
```

```mermaid
flowchart TB
    UI[Streamlit UI] --> Client[MCP client]
    CLI[Interactive CLI] --> Core[RAG core]
    Python[Python API] --> Core
    Client --> Server[MCP JSON-RPC server]
    Server --> Core
    Core --> Ollama[Local Ollama service]
    Core --> Data[(Local documents and vector store)]
```

## Measured Retrieval

The checked-in synthetic benchmark uses 12 fixed chunks and 18 golden queries
with `qwen3-embedding:0.6b`. It is a regression aid, not a claim of general
retrieval quality.

| Mode | Hit Rate@3 | Recall@3 | MRR |
|---|---:|---:|---:|
| Dense | 1.000 | 0.972 | 0.972 |
| Hybrid BM25 + dense + RRF | 1.000 | 0.972 | 1.000 |

Reproduce the full report, including per-query rankings and local latency:

```bash
python scripts/eval_retrieval.py
```

See [the evaluation report](evaluation/results/latest.md), its
[machine-readable results](evaluation/results/latest.json), and the fixed
[golden queries](evaluation/golden_queries.json).

## Design Decisions

- **Hybrid by default:** dense search catches paraphrases while BM25 catches
  exact identifiers; RRF combines ranks without pretending their raw scores are
  calibrated.
- **FAISS + SQLite:** FAISS provides exact local cosine search; SQLite keeps
  inspectable metadata and recovery vectors behind a replaceable `VectorStore`
  boundary.
- **RRF before another model:** the optional cross-encoder is lazy-loaded only
  when measured gains justify its package, model footprint, and latency.
- **Local-first interfaces:** Ollama keeps documents and prompts local, while
  MCP separates the engine from Streamlit, CLI, and Python clients.

## Current Limitations

- Conversation history is in-memory and recency-only; process restart loses it.
- Citations identify source files, not exact page or character spans.
- The local FAISS/SQLite implementation assumes one writer and caps exact flat
  search at 100,000 vectors.
- The checked-in evaluation corpus is deliberately small and synthetic; its
  numbers are regression evidence, not a general benchmark.
- HTTP/WebSocket MCP transports and real LLM answer quality are not covered by
  the default offline suite.

## Quick Start

Prerequisites: Python 3.8+, [Ollama](https://ollama.com/download), and roughly 4 GB of free RAM for the default local models.

```bash
git clone https://github.com/Sukalyan2003/RAG-Chatbot.git
cd RAG-Chatbot
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Start Ollama and download the configured models:

```bash
ollama serve
ollama pull qwen3:4b-instruct
ollama pull qwen3-embedding:0.6b
```

Verify the environment, then launch one interface:

```bash
python health_check.py

# MCP-backed web UI
streamlit run src/ui/streamlit_app_mcp.py

# Or the interactive CLI
python -m src.core.final_rag_system --interactive --role User
```

Streamlit listens on `http://localhost:8501` by default. To use the optional HTTP/WebSocket MCP transports, also install `mcp-requirements.txt`.

## Programmatic Usage

```python
from src.core.final_rag_system import FinalRAGChatbot

with FinalRAGChatbot(role="User") as bot:
    bot.load_documents("data/documents/")
    print(bot.chat("Summarize the loaded documents"))
```

`load_documents` accepts a single supported file, a recursively scanned directory, a URL, or a list of those sources. Duplicate chunks are skipped on repeated loads.

## Test

The automated suite uses fake numeric and Ollama integrations, so CI does not download models or call a live service.

```bash
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q
```

The tests cover configuration, input validation, multi-format parsing, hybrid retrieval, vector-store compatibility, MCP initialization and tools, deduplication, streaming, and end-to-end load/chat behavior.

## Configuration and Data

Runtime settings live in [`config/config.json`](config/config.json), including model names, retrieval limits, role permissions, paths, security controls, and hardware auto-tuning. Local documents, embeddings, logs, and exports belong under `data/`; the repository keeps only `.gitkeep` placeholders in those directories.

Do not add private documents, API keys, embeddings derived from sensitive data, or runtime logs to version control.

This project is source-available for inspection but is not open source. See [LICENSE](LICENSE); all rights are reserved.

## Documentation

- [Complete system reference](docs/README.md)
- [Quick-start guide](docs/QUICKSTART.md)
- [MCP setup](docs/MCP_QUICKSTART.md)
- [Streamlit guide](docs/STREAMLIT_GUIDE.md)
- [60–90 second demo script](docs/DEMO.md)
- [Hiatus release candidate notes](docs/HIATUS_RELEASE.md)
- [MCP conversion notes](docs/MCP_CONVERSION_SUMMARY.md)

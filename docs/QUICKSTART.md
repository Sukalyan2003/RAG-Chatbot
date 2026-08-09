# Quick Start

Fastest path from a clean checkout to a working chatbot.

## 1. Prerequisites

- Python 3.8+
- A local Ollama install (default backend). [Install instructions](https://ollama.com/download).
- About 4 GB of free RAM. More if you pull larger models.

## 2. Install Python Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate          # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -r mcp-requirements.txt  # optional, for HTTP/WebSocket MCP transport
```

## 3. Start Ollama and Pull the Models

```bash
ollama serve
ollama pull qwen3:4b-instruct          # default chat model
ollama pull qwen3-embedding:0.6b       # default embedding model
```

You can change the models in `config/config.json` (`llm.model`, `embedding.model`). Changing `embedding.model` backs up and resets the incompatible FAISS/SQLite store on next start; re-ingest the documents afterward. Existing incompatible backups are not overwritten.

## 4. Verify the Install

```bash
python health_check.py
```

This walks through Python version, required packages, optional packages, config validation, file structure, data directories, Ollama reachability, model availability, core/MCP module imports, and a small smoke test.

## 5. Run It

Pick one entrypoint:

```bash
# Streamlit UI backed by the MCP server (recommended)
streamlit run src/ui/streamlit_app_mcp.py

# Streamlit UI with direct in-process imports
streamlit run src/ui/streamlit_app.py

# Interactive CLI
python -m src.core.final_rag_system --interactive --role User

# Run the MCP server alone (stdio)
python launch_mcp_server.py --config config/config.json
```

Streamlit serves at `http://localhost:8501` by default.

## 6. Basic Programmatic Usage

```python
from src.core.final_rag_system import FinalRAGChatbot

with FinalRAGChatbot(role="User") as bot:
    bot.load_documents("data/documents/")   # file, directory, or URL
    print(bot.chat("What is artificial intelligence?"))
    print(bot.get_stats())
```

`load_documents` accepts:

- A single file path (`.pdf`, `.docx`, `.txt`, `.md`, `.json`, `.csv`).
- A directory (walked recursively, dotfiles skipped).
- A `http://` or `https://` URL.
- A list of any of the above.

Duplicate chunks are detected on reload, so you can re-run loading safely.

## 7. Roles

| Role | Response length | MCP tools |
|------|-----------------|-----------|
| `Admin` | detailed | chat, load_documents, get_stats, clear_conversation, clear_documents, analyze_query, search_documents |
| `Expert` | detailed | chat, get_stats, analyze_query, search_documents |
| `User` | concise | chat, get_stats, analyze_query, search_documents |
| `Guest` | brief | chat, search_documents |

Switch role per call: `FinalRAGChatbot(role="Admin")` or `await rag.chat(query)` after setting `rag.role = "Admin"`.

## 8. Async / MCP Path

```python
import asyncio
from src.mcp.client import MCPIntegratedRAG

async def main():
    async with MCPIntegratedRAG(role="User") as rag:
        print(await rag.chat("Summarize the loaded documents"))
        stats = await rag.get_stats()
        print(stats)

asyncio.run(main())
```

## 9. Examples

```bash
python src/examples/basic_usage.py            # text/PDF ingestion + chat
python src/examples/document_processing.py    # multi-format walkthrough
python src/examples/advanced_features.py      # role gating, analytics, exports
python src/examples/mcp_examples.py --interactive   # MCP demo loop
```

## 10. Troubleshooting

- **`Ollama service check failed`** - start `ollama serve`, confirm the URL in `config/config.json`, and pull the configured models.
- **`requests package required`** - the active venv is missing core deps; rerun `pip install -r requirements.txt`.
- **`Sentence transformers not available`** - only required if you switched `embedding.provider` to `sentence_transformers`; `pip install sentence-transformers` or switch back to `ollama`.
- **Stale embeddings** - call `chatbot.clear_documents(delete_cache=True)` or remove `data/embeddings/store.faiss` and `store.sqlite` while the app is stopped, then re-ingest.
- **Logs** - daily files under `data/logs/rag_system_YYYYMMDD.log`. Bump `system.log_level` to `DEBUG` for verbose tracing.

### Migrating the legacy pickle

If this installation has `data/embeddings/embeddings_cache.pkl`, migrate it once before ingesting new documents:

```bash
python scripts/migrate_pickle_to_faiss.py
```

Only migrate a pickle created by this application in a trusted environment: loading an untrusted pickle can execute code. The script verifies the imported count before renaming the original to `embeddings_cache.pkl.bak`, and refuses to overwrite an existing backup or non-empty target store.

## 10b. Tuning for small GPUs (≤ 4 GB VRAM)

The engine auto-tunes Ollama settings to the detected hardware. With the defaults
in `config/config.json` (`llm.num_ctx: "auto"`, `system.ollama_env.*: "auto"`,
`system.auto_tune: true`), the engine probes VRAM via `nvidia-smi` and picks:

| Tier | VRAM | `num_ctx` | `kv_cache_type` | `num_gpu` | `keep_alive` |
|------|------|-----------|-----------------|-----------|--------------|
| cpu     | none      | 2048 | f16   | 0   | 10m |
| tight   | ≤ 5 GB    | 2048 | q8_0  | 999 | 24h |
| mid     | ≤ 9 GB    | 4096 | f16   | 999 | 24h |
| ample   | > 9 GB    | 8192 | f16   | 999 | 24h |

To pin a specific value, replace `"auto"` with the value you want - explicit
config always wins over auto-detection. To disable detection entirely, set
`system.auto_tune: false`.

`OLLAMA_*` env vars only affect the `ollama serve` process, which is started
by you. The engine exports them into its own process for inheritance, but
for the Ollama server to honour them, set them in the shell that runs
`ollama serve`:

```bash
export OLLAMA_NUM_GPU=999 OLLAMA_KV_CACHE_TYPE=q8_0 OLLAMA_KEEP_ALIVE=24h
ollama serve
```

`keep_alive` is the most impactful for interactive use - cold-loading a 4B
model on a 4 GB card takes seconds; keeping it resident for 24 hours
amortizes that across the session.

## 11. Configuration Cheatsheet

```python
from src.core.final_rag_system import FinalRAGChatbot

bot = FinalRAGChatbot(custom_config={
    "system": {"log_level": "DEBUG"},
    "embedding": {"provider": "ollama", "model": "qwen3-embedding:0.6b"},
    "retrieval": {"max_results": 8, "similarity_threshold": 0.25},
})
```

`custom_config` is shallow-merged into the JSON config at startup. To change anything reliably, edit `config/config.json` directly.

---

Next stops: [MCP_QUICKSTART.md](MCP_QUICKSTART.md) for the MCP path,
[STREAMLIT_GUIDE.md](STREAMLIT_GUIDE.md) for the UI, and the
[interview Q&A](<../../INTERVIEW Prep for RAG Chatbot.md>) for deeper design
discussion.

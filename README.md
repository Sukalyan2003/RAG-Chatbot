# Ask your documents

[![CI](https://github.com/Sukalyan2003/RAG-Chatbot/actions/workflows/ci.yml/badge.svg)](https://github.com/Sukalyan2003/RAG-Chatbot/actions/workflows/ci.yml)

A local app that answers questions about your own files and links every statement to the page it came
from. Everything runs on your machine: Ollama for the answer and search models, one web page, no cloud.

## Start

Python 3.11, [Ollama](https://ollama.com/download), and about 4 GB of GPU memory for the default models.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen3-embedding:0.6b          # and the answer model named in config/config.json
python health_check.py
python src/web/server.py --port 8512       # then open http://127.0.0.1:8512
```

`RAG_CONFIG_PATH` selects another configuration file, and with it another index.

## What the page does

- **Ask.** Answers use only your documents. "Doc 2, p. 5" and the source names open the file at that page.
- **Queue.** While an answer is being written, *Add to queue* (Ctrl+Enter) lines up the next question.
  Waiting questions can be edited, reordered or removed. *Stop* ends the current answer and keeps its text.
- **Documents.** Add PDF, TXT, MD, JSON or CSV files, or a web page.
- **Quotes.** Exact keyword search over a notes folder, with line numbers and no model.
- **Overview, Settings, Export.**

An AI agent can use the same engine through MCP: see [docs/MCP_QUICKSTART.md](docs/MCP_QUICKSTART.md).

## How an answer is made

```mermaid
flowchart LR
    Files --> Split[Passages with page numbers] --> Index[(FAISS + SQLite, BM25)]
    Question --> Search[Meaning + keyword search, merged by rank] --> Choose
    Index --> Search
    Choose[Code picks the passages] --> Model[Local model writes] --> Check[Code checks] --> Page[Answer with page links]
```

The model only writes. Code decides which passages it reads (every document for an overview, the best few
and their neighbours for a narrow question, the previous ones first for a follow-up), sorts numeric tables beforehand, names
numbers in the answer that no passage contains, and finds the page behind each citation.

## Limits

- The 4B model can still misread a passage. Open the citation when it matters.
- Reading dominates the time: about 175 tokens a second on a GTX 1650, so 10–20 s before a new answer starts.
- Scanned PDFs without a text layer are not read. The conversation is lost when the server restarts.

## Measured Retrieval

On 18 fixed synthetic queries, adding BM25 and reciprocal rank fusion to dense retrieval
raised mean reciprocal rank from 0.972 to 1.000. Hit Rate@3 stayed at 1.000 and Recall@3
stayed at 0.972. The [dense and hybrid report](evaluation/results/latest.md) records
the comparison and settings. The [SciFact lexical report](evaluation/results/beir-scifact-lexical-2026-11-02.md)
uses a separate corpus and model-free search. Both reports measure retrieval. The
samples and labels limit what they can tell us about general quality or generated answers.

## Develop

`python -m pytest -q` runs offline with fake models. [PROJECT_MODEL.md](PROJECT_MODEL.md) explains the code,
[ROADMAP.md](ROADMAP.md) lists what is left, [docs/LEXICAL_SEARCH.md](docs/LEXICAL_SEARCH.md) covers Quotes.

Source-available for inspection, not open source. See [LICENSE](LICENSE).

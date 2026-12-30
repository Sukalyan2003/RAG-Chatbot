# Offline text search: current milestone

This mode searches explicit local Markdown/text files without an embedding model
or LLM. It returns literal quotations, source paths, line/character locators and
the SHA-256 of the exact file version. It does not generate answers, follow web
links, inspect Git history or access private notes. The existing model-backed
chat/MCP interfaces remain separate and still require their configured models.

Owner scope confirmed 2 November 2026: search/citations first, generated answers
later. Original files stay untouched. The index retains only the current
successful snapshot until refreshed or explicitly cleared. Changed/deleted
passages disappear after a successful refresh; failed refreshes keep the prior
snapshot. No document history is kept.

## Start

Run the web page (`python src/web/server.py --port 8512`) and open **Quotes**. The synthetic demo folder under
`data/cache/lexical-demo-2026-11-02/` is preselected; choose another folder under *Notes folder and index*.

## One short owner check, then stop building

1. Search **Harbor current ingestion retry attempts**. Read the quotations. The
   current synthetic policy says three attempts; an explicitly obsolete note
   says five. Search retrieves passages; it does not decide which is true.
   The obsolete note can rank first on keyword frequency; result order is not a
   decision about which policy applies.
2. Open **Citation details [1]**. Check that the filename/lines correspond to the
   displayed quote. The full file digest and character range identify its source
   version. Nothing is independently verified by the presence of a citation.
3. Search **quasarzebra**. Expect **No keyword matches**, with a reminder that
   this does not prove the answer is absent.
4. Search **Harbor ingestion monthly subscription price**. It returns related
   passages, but none supplies a price. This is the keyword-search limitation to
   understand before adding generated answers. No price should be invented.

Report wrong/missing quotations, confusing controls, or a source mismatch. Once
these work, pause feature additions and walk through one query with the AI:
selected files → exact spans → SQLite FTS/BM25 → ranked quotations → citation.
Owner usability and understanding are still pending; tests do not establish them.

## Refresh, removal and clearing

Open **Source and index** to see the active source folder. **Refresh index** reads
only the explicitly selected root and replaces the derived snapshot atomically.
The index file must be outside that root and separate from FAISS metadata.
**Clear derived index** removes indexed passages and successful-refresh metadata,
leaving original files untouched. Refresh again before searching.

Changing the folder/rules requires a separate index, preventing accidental reuse
of another corpus. Hidden paths, `.git`, `.obsidian`, attachments, trash, generated
folders and symlinks are excluded. UTF-8 `.md`/`.txt` are supported. Default bounds
are 2 MB/file, 100 MB/source scan and 10,000 files. CLI globs are relative and
case-sensitive. Source content is shown literally, so Markdown images/scripts do
not become active UI content. WSL/Linux also checks opened file handles against
the allowed root; equivalent hostile concurrent-path behavior on Windows is not
qualified.

Headings and wikilinks are captured as navigation metadata. Frontmatter is
excluded from prose search. This is not complete Obsidian metadata/backlink
support, PDF parsing or semantic search.

## CLI alternative

```bash
.venv/bin/python -m src.core.lexical_search --root data/cache/lexical-demo-2026-11-02/notes --index data/cache/lexical-demo-2026-11-02/index.sqlite3 --query 'Harbor current ingestion retry attempts' --k 3 --json
```

Add `--sync` to refresh first. Query errors and unavailable/corrupt/mismatched
indexes exit with status 2; they do not silently become empty results.

On a fresh checkout, prepare the synthetic demo and a new measurement record:

```bash
.venv/bin/python scripts/eval_lexical.py --workspace data/cache/lexical-demo-2026-11-02 --output data/cache/lexical-demo-run.json --report data/cache/lexical-demo-run.md
```

Run that preparation only when the folder does not already exist. It never
overwrites an existing workspace/report. To repeat the benchmark without keeping
demo files, omit `--workspace` and choose new report filenames.

## Measured scope

[The dated report](../evaluation/results/lexical-2026-11-02.md) measures the actual
search path on 20 synthetic files and 32 queries: 24 answerable, eight deliberately
unanswered. Ten repeated passes use a fixed shuffled order. It records setup,
first-pass and warm timings, Recall@3/Hit Rate/MRR, unanswered-query false hits,
per-category results and exact-quote integrity. JSON retains source/code/query
hashes, all returned passages, rankings and raw query timings.

Labels were authored with the controlled fixture; they are not independent
human judgments or a public benchmark. Do not compare its model-free timings as
a speedup over July's dense/hybrid embedding measurements. The global
`health_check.py` still reports missing chat/embedding weights; that does not
prevent this mode from working. It does block the separate model-backed demo.


### Public retrieval check

[BEIR SciFact test report](../evaluation/results/beir-scifact-lexical-2026-11-02.md):
5,183 public abstracts, 9,197 passages, all 300 test questions. At three returned
passages, Recall@3 is **0.667**, Hit Rate@3 **0.683**, MRR **0.610**; repeated
search P50 **5.232 ms**, P95 **9.949 ms** on the recorded machine. This measures
retrieval only. It is a custom passage-ranking run scored against document labels,
so it is not a standard BEIR leaderboard score. The public split has no explicit
unanswerable questions. The controlled fixture's **50% no-answer false-hit rate**
therefore remains a separate, important limitation.

One public question was rejected by the existing shared input validator because
ordinary prose resembled a blocked code pattern (`system (`). It stays in the
benchmark as an execution failure and retrieval miss. The query was not rewritten,
dropped or used to tune the search code. Technical-query validation needs a
separate focused review; this milestone does not change the legacy policy.

The public report retains identifiers, rankings, hashes/spans and raw timings,
without redistributing abstracts, claims or quotations. Original attribution and
license links are in the report. To reproduce, download the checksum-
pinned archive again (the local copy was cleared on 25 December 2026) and choose unused output paths:

```bash
.venv/bin/python scripts/eval_beir_lexical.py --archive data/cache/beir-scifact-2026-11-02.zip --output data/cache/scifact-repeat.json --report data/cache/scifact-repeat.md
```

The script never downloads data or models. The original archive is public data;
only the synthetic notes are loaded by the UI by default.

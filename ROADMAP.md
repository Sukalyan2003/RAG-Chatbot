# RAG (final chatbot) roadmap

The only plan for this repository. What exists is in `PROJECT_MODEL.md`, `README.md` and `docs/`; this
file lists only what is left.

**Goal:** an offline, text-focused app you would choose instead of NotebookLM for your own notes and Git
history. The evidence does not support that claim yet: about 16 hand-checked questions on three papers, 18 synthetic
retrieval questions, one public keyword-search run (BEIR SciFact Recall@3 0.667), and a small local model (4B).

**Today:** one web page (port 8512) for cited answers, exact quotes, documents and settings, plus an MCP
server for agents. Answers link to the page they came from. First real use was on 25 December 2026, with three
papers. Answer accuracy has only been checked by hand on about a dozen questions.

**Feature freeze:** nothing under "Next" or "Later" starts until real use names the friction.

## Rules every item keeps

- Originals are never modified. Derived indexes and summaries record source version, model and prompt,
  and are invalidated when the source changes. Generated output never indexes itself.
- The notes vault is not touched without explicit, scoped permission (allowed path, current files or
  history, exclusions, output location). Read-only indexing counts as access.
- No private text goes to a cloud model; any cloud escalation is opt-in with a preview of the exact
  payload. Retrieved text is untrusted data, never instructions.
- Every component must fix a measured failure. Record the failure, the smallest fix, an ablation and its
  cost in quality, latency, tokens and complexity; remove components that do not earn their place.
- Context budgets use the real tokenizer. In the 8,192-token window, instructions, evidence, metadata, output and a
  reserve must all fit; reduce scope rather than silently drop constraints.

## Now: use, evaluate and fix known defects (allowed during the freeze)

1. **Owner use** on the documents the owner adds by hand. Decided 25 December: no notes-vault access; do not ask again.
2. **Evaluation foundation.** Frozen real tasks with answer keys; a no-retrieval baseline and negative
   (no-answer) controls; per-stage diagnosis (retrieval, missing evidence, generation); repeated timed
   runs with cold and warm split, p50 and p95; dataset, hardware, model and config recorded with every
   result. Evaluate through `chat()`, not through retrieval alone: the choice of passages happens after retrieval.
3. **Harder benchmark slices:** exact identifiers, metadata and date constraints, "find all" queries,
   multi-hop questions across documents, and near-duplicate distractors, scored per slice with graded
   relevance.
4. **Known misses, to put in the frozen set first:**
   - "How many subjects were in the study, and was anyone excluded?" answers 106 of 109 correctly but says no
     exclusions are mentioned, although the paper names them. "Who was excluded, and why?" works.
   - The follow-up "Did leaving them out change the result?" says "not covered", although page 4 answers it.
   - Off-topic questions still get passages, because hybrid search has no "nothing fits" limit. The model then says
     "not covered", correctly, after about 15 seconds. Set a limit only with the no-answer controls of item 2.

## Next: candidates once the freeze ends (ranked)

1. **Notes, lexical first (R0).** A source profile with allowed root, include and exclude rules; prune
   `.obsidian`, `.git`, trash, attachments and symlink escapes; parse headings, frontmatter, aliases,
   tags and wikilinks with stable locators. Lexical only, no embedding needed; shows coverage and
   exclusions.
2. **Stemming in the lexical index** (as RAGFlow added). Cheap, raises recall; measure it on the slices.
3. **Heading-aware chunking and section citations.** Keep each document's heading tree, cite the section
   path (as LightRAG and RAGFlow PageIndex do), and compare chunkers in the harness.
4. **Highlight the cited sentences.** Clicking a citation opens the document beside the chat at the right page
   with the matching sentences marked (as Open WebUI and Kotaemon do); today it opens the page in a new tab.
   Hovering shows the start of the passage. Code finds the sentences, not the model. Score citation correctness
   separately from answer quality.
5. **Git timeline (R1).** Bounded read-only Git commands (no raw `.git` ingestion, no external diff or
   textconv); commit, path, blob and span for every passage; a deterministic "what changed when" view the
   chat can cite. Tests cover root commits, renames, deletions, merges, shallow and rewritten history.
   "First seen in history" is not a creation date; a deletion is not a changed belief.
6. **Metadata-aware hybrid retrieval.** Source, type and date filters narrow both the dense and BM25
   candidates; tests prove filtered-out chunks never return.
7. **Related-notes panel** from the existing embeddings, no model call (as Smart Connections does).
8. **Saved chats.** Conversations survive a server restart, and can be listed, reopened, searched and deleted;
   a source keeps its number for the whole conversation (as Open WebUI does). Then choose context by relevance
   rather than recency.
9. **Retrieval router:** decide whether to retrieve and from which source (notes or Git), kept only if
   the harness shows a gain (as Open WebUI does).
10. **Save an answer as a note,** kept out of the index by default.
11. **Whole short file or passages, per question** (as Open WebUI's "Full text" switch): only when the file fits
    the 8,192-token window, with the expected reading time shown first (about 175 tokens a second here).
12. **Named collections** (for example "EEG papers") to limit a question to one set of documents.

**Why not switch to Open WebUI (checked 25 December 2026):** the same local model would answer, so quality would
not improve; its defaults do not suit a 4 GB GPU; the table-order and number checks here would be lost; Git history
would still have to be built. Reconsider if several users or many file types and connectors are needed. Copy ideas,
not code: its licence has branding conditions.

## Later: only when real use asks for it

- **More sources:** audio and video transcripts (reuse Video-editor's transcription) and YouTube links.

- **Summaries (R2):** cached note summaries, then topic or year summaries, each tied to exact source
  versions and invalidated on change; compared against raw retrieval on the same questions.
- **Dense retrieval and reranking for notes (R3)** only when measured lexical misses justify the cost.
- **Score each evidence chunk before answering** (as PaperQA does), only if the harness shows a gain;
  it costs extra 4B calls.
- **Corpus lifecycle:** provenance, integrity checks, an optional file watcher, freshness- and
  permission-aware retrieval.
- **Structure and extraction quality** checks per file type; OCR and optional vision for scans.
- **Operations:** structured debug traces, version-correct response caching, per-chat model choice,
  a prompt library, a lock around index mutations, typed public API with `mypy --strict` on `src/core/`.
- **Recursive or agentic retrieval** only when the harder benchmark shows repeatable multi-hop failures
  that one-pass retrieval cannot fix; a bounded tool loop needs an explicit action boundary.
- **Public demo** on public text, only with separate approval of host, data and the outward action.

## Not planned unless a frozen real evaluation shows the need

Knowledge graphs and GraphRAG, autonomous wiki or memory compilers, agent-written lessons, multi-agent or
recursive RAG by default, HyDE, query decomposition on every request, a new reranker or semantic chunker
for fashion, generated confidence scores, permanent inferred user profiles, a monitoring stack, and
Docker-based components (several of the closest tools now require Docker).

## Done means

For each milestone: integrate overlapping changes and remove dead code; reconcile this roadmap,
`PROJECT_MODEL.md` and `README.md` with what works; run `pytest` and the relevant evaluation, and record
exact results with conditions; keep private data and runtime indexes out of commits; commit when
authorized; hand back one usable slice and use it before building more.

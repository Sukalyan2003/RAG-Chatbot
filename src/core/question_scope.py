"""Decide in plain code which passages a question needs.

Similarity search finds the paragraph that looks most like the question. That is right for "what was
the sample size?" and wrong for "give me an overview" or "how do the papers relate?", where every
document has to be represented. No model is involved in this choice.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Dict, List

GREETING = re.compile(r"^\W*(hi|hello|hey|yo|thanks|thank you|thx|ok|okay|good (morning|afternoon|evening))\W*$", re.I)
SEVERAL = re.compile(
    r"\b(documents|docs|papers|files|pdfs|articles|studies|reports|library|collection|everything|both"
    r"|each (one|other|of them)|(each|every)( \w+){0,2} (paper|document|file|article|study)|all (of them|two|three|four|five))\b", re.I)
WHOLE = re.compile(r"\b(overview|summar\w*|gist|main (points?|ideas?|findings?)|key (points?|ideas?|findings?|takeaways?)|tl;?dr)\b", re.I)
BROAD = re.compile(r"\b(explain|describe|reconcile|relate|connect|combine|synthesi[sz]e|together|in common|compare|what are)\b.*", re.I)
ONE_DOCUMENT = re.compile(r"\b(paper|document|file|pdf|article|study|talk|report)\b", re.I)
REFERS_BACK = re.compile(r"\b(it|its|that|this|these|those|they|them|their|he|she|his|her|the (first|second|third|last|other) one|former|latter)\b", re.I)
LIMITS = re.compile(r"\b(limit\w*|weakness\w*|caveat\w*|shortcoming\w*|(not|never|n.t|fail\w*) (prove|show|establish|test|evaluate)\w*|admit\w*)", re.I)
LIMITATION = re.compile(r"\blimitations?\b", re.I)
CONCLUSION = re.compile(r"^\W*(?:[IVX\d]+(?:[.\-][A-Z\d]*)*\s+)?(conclusions?|concluding remarks|summary)\b", re.I | re.M)
COMMON = {"with", "from", "what", "that", "this", "about", "into", "changes", "related", "using", "based", "paper", "study",
          "report", "document", "teach", "practice", "putting", "final", "draft", "copy", "version"}


def is_greeting(question: str) -> bool:
    return bool(GREETING.match(question))


def search_text(question: str, previous_questions: List[str]) -> str:
    """A follow-up such as "why did they exclude them?" is searched together with the question before it."""
    if previous_questions and not SEVERAL.search(question) and (REFERS_BACK.search(question) or len(question.split()) <= 4):
        return f"{previous_questions[-1]} {question}"
    return question


def by_document(chunks: List[Dict]) -> Dict[str, List[Dict]]:
    grouped: Dict[str, List[Dict]] = {}
    for chunk in chunks:
        grouped.setdefault(chunk.get("metadata", {}).get("source", "Unknown"), []).append(chunk)
    return grouped


def documents_in_scope(question: str, sources: List[str]) -> List[str]:
    """Documents that must be represented as a whole; empty for an ordinary factual question."""
    words = {source: {w for w in re.findall(r"[a-z]{4,}", Path(source).stem.lower())} - COMMON for source in sources}
    counts = Counter(w for names in words.values() for w in names)
    asked = set(re.findall(r"[a-z]{4,}", question.lower()))
    named = [s for s in sources if any(counts[w] == 1 for w in words[s] & asked)]
    if SEVERAL.search(question):
        return named if len(named) > 1 else list(sources)
    if WHOLE.search(question):
        return named or list(sources)
    if named and ONE_DOCUMENT.search(question):
        return named
    return []


def choose_passages(question: str, chunks: List[Dict], ranked: List[Dict], limit: int, max_chars: int,
                    earlier: List[Dict] | None = None) -> List[Dict]:
    """Passages for the model, grouped by document in reading order and within ``max_chars``.

    For a follow-up, ``earlier`` holds the passages of the answer before it. They stay in front, unchanged,
    so the model reads only what is new: this GPU reads about 175 tokens a second.
    """
    grouped = by_document(chunks)
    numbers = {source: i for i, source in enumerate(grouped, start=1)}
    scope = documents_in_scope(question, list(grouped))

    def key(chunk):
        meta = chunk.get("metadata", {})
        return meta.get("source", "Unknown"), meta.get("chunk_id"), meta.get("item_id"), meta.get("row_id"), chunk["content"]

    def with_neighbours(best: List[Dict]) -> List[Dict]:
        """The best passage, the ones just before and after it, then the rest: answers are often cut at a boundary."""
        if not best:
            return []
        own = grouped.get(best[0].get("metadata", {}).get("source", "Unknown"), [])
        at = next((i for i, chunk in enumerate(own) if key(chunk) == key(best[0])), None)
        around = [] if at is None else own[max(0, at - 1):at] + own[at + 1:at + 2]
        return [best[0], *around, *best[1:]]

    wanted: List[Dict] = []
    if scope:
        ranked_by_source = by_document(ranked)
        per_document = []
        for source in scope:
            own = grouped[source]
            closing = [c for c in own if CONCLUSION.search(c["content"])][-1:]
            if LIMITS.search(question):  # authors file these under "limitations", whatever the question calls them
                closing = [c for c in own if LIMITATION.search(c["content"])][:2] + closing
            per_document.append([*own[:1], *closing, *ranked_by_source.get(source, [])[:2], *own[1:2]])
        # One passage per document in turn, so a small budget still covers every document.
        for position in range(max(map(len, per_document))):
            wanted.extend(group[position] for group in per_document if position < len(group))
    wanted.extend(ranked[:limit] if scope else with_neighbours(ranked[:max(1, limit - 1)]))

    # A narrow question that spans documents ("do both use the same data?") needs no tour of each one.
    broad = len(scope) if WHOLE.search(question) or BROAD.search(question) else 0
    chosen, seen, used = [], set(), 0
    if earlier and not scope:
        present = {key(chunk) for chunk in chunks}  # a document may have been removed since
        earlier = [{**chunk, "whole_documents": 0} for chunk in earlier if key(chunk) in present]
        seen, used = {key(chunk) for chunk in earlier}, sum(len(chunk["content"]) for chunk in earlier)
        wanted = with_neighbours(ranked[:3])
    else:
        earlier = []
    for chunk in wanted:
        if key(chunk) in seen or ((chosen or earlier) and used + len(chunk["content"]) > max_chars):
            continue
        seen.add(key(chunk))
        used += len(chunk["content"])
        chosen.append({**chunk, "whole_documents": broad, "doc_number": numbers.get(chunk.get("metadata", {}).get("source", "Unknown"), 0)})
    return earlier + sorted(chosen, key=lambda c: (c["doc_number"], c["metadata"].get("chunk_id") or 0))

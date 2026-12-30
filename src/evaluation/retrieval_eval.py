"""Dataset validation, retrieval metrics, and report rendering."""

from __future__ import annotations

import hashlib
import json
import platform
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple


def load_dataset(corpus_path: Path, golden_path: Path) -> Tuple[List[Dict], List[Dict]]:
    """Load and validate a corpus and its relevance judgments."""
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    golden = json.loads(golden_path.read_text(encoding="utf-8"))
    validate_dataset(corpus, golden)
    return corpus, golden


def validate_dataset(corpus: Any, golden: Any) -> None:
    """Reject malformed or ambiguous evaluation fixtures."""
    if not isinstance(corpus, list) or not corpus:
        raise ValueError("Corpus must be a non-empty JSON list")
    if not isinstance(golden, list) or not golden:
        raise ValueError("Golden queries must be a non-empty JSON list")

    corpus_ids = _unique_required_strings(corpus, "id", "corpus")
    _unique_required_strings(golden, "id", "golden queries")

    for item in corpus:
        if not isinstance(item.get("content"), str) or not item["content"].strip():
            raise ValueError(f"Corpus item {item.get('id')!r} needs non-empty content")
    for item in golden:
        if not isinstance(item.get("query"), str) or not item["query"].strip():
            raise ValueError(f"Golden query {item.get('id')!r} needs non-empty query text")
        relevant = item.get("relevant_ids")
        if not isinstance(relevant, list) or any(not isinstance(value, str) for value in relevant):
            raise ValueError(f"Golden query {item['id']!r} needs relevant_ids")
        if 'answerable' in item and not isinstance(item['answerable'], bool):
            raise ValueError("answerable must be a boolean when supplied")
        if not relevant and item.get('answerable') is not False:
            raise ValueError(f"Golden query {item['id']!r} needs relevant_ids or explicit answerable=false")
        if relevant and item.get('answerable') is False:
            raise ValueError("An unanswerable query must have empty relevant_ids")
        if len(relevant) != len(set(relevant)):
            raise ValueError(f"Golden query {item['id']!r} has duplicate relevant_ids")
        unknown = set(relevant) - corpus_ids
        if unknown:
            raise ValueError(
                f"Golden query {item['id']!r} references unknown corpus ids: "
                f"{sorted(unknown)}"
            )


def _unique_required_strings(items: Sequence[Dict], field: str, label: str) -> set[str]:
    values: List[str] = []
    for item in items:
        value = item.get(field) if isinstance(item, dict) else None
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Every {label} item needs a non-empty string {field!r}")
        values.append(value)
    if len(values) != len(set(values)):
        raise ValueError(f"{label.capitalize()} contain duplicate {field} values")
    return set(values)


def corpus_hash(corpus: Sequence[Dict]) -> str:
    """Return a stable digest of the exact evaluation corpus."""
    canonical = json.dumps(corpus, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def calculate_metrics(
    judgments: Sequence[Dict], rankings: Dict[str, Sequence[str]], k: int
) -> Dict[str, float]:
    """Answerable-query Hit Rate/Recall/MRR; explicit no-answer cases separately."""
    if k <= 0:
        raise ValueError("k must be positive")
    hits: List[float] = []
    recalls: List[float] = []
    reciprocal_ranks: List[float] = []
    abstentions: List[float] = []

    for judgment in judgments:
        relevant = set(judgment["relevant_ids"])
        ranked = list(rankings.get(judgment["id"], []))[:k]
        if not relevant:
            if judgment.get('answerable') is not False:
                raise ValueError("Empty relevance labels require explicit answerable=false")
            abstentions.append(float(not ranked))
            continue
        matched = relevant.intersection(ranked)
        hits.append(float(bool(matched)))
        recalls.append(len(matched) / len(relevant))
        first_rank = next(
            (rank for rank, item_id in enumerate(ranked, start=1) if item_id in relevant),
            None,
        )
        reciprocal_ranks.append(1.0 / first_rank if first_rank else 0.0)

    metrics = {
        f"hit_rate@{k}": statistics.fmean(hits) if hits else 0.0,
        f"recall@{k}": statistics.fmean(recalls) if recalls else 0.0,
        "mrr": statistics.fmean(reciprocal_ranks) if reciprocal_ranks else 0.0,
    }
    if abstentions:
        metrics['no_answer_abstention_rate'] = statistics.fmean(abstentions)
        metrics['no_answer_false_hit_rate'] = 1 - metrics['no_answer_abstention_rate']
    return metrics


def latency_summary(latencies_ms: Sequence[float]) -> Dict[str, float]:
    """Summarize measured per-query retrieval latency."""
    if not latencies_ms:
        raise ValueError("At least one latency measurement is required")
    ordered = sorted(latencies_ms)
    p95_index = min(len(ordered) - 1, int(0.95 * len(ordered)))
    return {
        "mean_ms": statistics.fmean(ordered),
        "median_ms": statistics.median(ordered),
        "p50_ms": statistics.median(ordered),
        "p95_ms": ordered[p95_index],
    }


def provenance(model: str, provider: str, corpus_digest: str) -> Dict[str, str]:
    """Capture enough runtime context to interpret, not universalize, a run."""
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "provider": provider,
        "corpus_sha256": corpus_digest,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }


def render_markdown(result: Dict[str, Any]) -> str:
    """Render a compact human-readable report from machine-readable results."""
    top_k = result["top_k"]
    hit_key = f"hit_rate@{top_k}"
    recall_key = f"recall@{top_k}"
    lines = [
        "# Retrieval Evaluation",
        "",
        "Small-corpus measurements for regression and comparison; these results do "
        "not establish general retrieval quality.",
        "",
        f"- Model: `{result['provenance']['model']}`",
        f"- Provider: `{result['provenance']['provider']}`",
        f"- Recorded run: {result['provenance'].get('generated_at', 'not recorded')}",
        f"- Corpus SHA-256: `{result['provenance']['corpus_sha256']}`",
        f"- Queries: {result['query_count']}",
        f"- Top K: {top_k}",
        "",
        "| Mode | Hit Rate@K | Recall@K | MRR | Mean ms | P50 ms | P95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in result["modes"]:
        metrics = mode["metrics"]
        latency = mode["latency_ms"]
        lines.append(
            f"| {mode['name']} | {metrics[hit_key]:.3f} | "
            f"{metrics[recall_key]:.3f} | {metrics['mrr']:.3f} | "
            f"{latency['mean_ms']:.1f} | {latency.get('p50_ms', latency['median_ms']):.1f} | "
            f"{latency['p95_ms']:.1f} |"
        )
    for skipped in result.get("skipped_modes", []):
        lines.append(f"\nSkipped `{skipped['name']}`: {skipped['reason']}.")
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- The corpus is intentionally small and synthetic.",
            "- Relevance labels are source-level, not graded passage judgments.",
            "- Latency includes query embedding and local retrieval but not answer generation.",
            "- Compare modes within this run; do not compare timings across different hardware.",
            "",
        ]
    )
    return "\n".join(lines)

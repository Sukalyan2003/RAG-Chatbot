#!/usr/bin/env python3
"""Run the hiatus-track retrieval evaluation against the configured embedder."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.embedding_manager import EmbeddingManager
from src.evaluation.retrieval_eval import (
    calculate_metrics,
    corpus_hash,
    latency_summary,
    load_dataset,
    provenance,
    render_markdown,
)


def evaluate(args: argparse.Namespace) -> dict:
    config = json.loads(args.config.read_text(encoding="utf-8"))
    corpus, golden = load_dataset(args.corpus, args.golden)
    documents = [
        {
            "content": item["content"],
            "metadata": {
                "source": f"evaluation:{item['id']}",
                "type": "evaluation",
                "eval_id": item["id"],
                "title": item.get("title", item["id"]),
            },
        }
        for item in corpus
    ]

    with tempfile.TemporaryDirectory(prefix="rag-retrieval-eval-") as store_path:
        run_config = copy.deepcopy(config)
        run_config["vector_store"]["path"] = store_path
        manager = EmbeddingManager(run_config)
        if not manager.add_documents(documents):
            raise RuntimeError("Failed to embed the evaluation corpus")

        modes = [("dense", False, False), ("hybrid", True, False)]
        skipped_modes = []
        if args.include_reranker:
            manager.config["retrieval"]["rerank_results"] = True
            if manager._get_reranker_model() is None:
                skipped_modes.append(
                    {
                        "name": "hybrid_cross_encoder",
                        "reason": "optional cross-encoder model unavailable",
                    }
                )
            else:
                modes.append(("hybrid_cross_encoder", True, True))

        mode_results = []
        for name, hybrid, rerank in modes:
            manager.config["retrieval"]["hybrid_enabled"] = hybrid
            manager.config["retrieval"]["rerank_results"] = rerank
            rankings = {}
            latencies = []
            for judgment in golden:
                started = time.perf_counter()
                results = manager.retrieve_documents(
                    judgment["query"],
                    max_results=args.top_k,
                    threshold=manager.config["retrieval"]["similarity_threshold"],
                )
                latencies.append((time.perf_counter() - started) * 1000)
                rankings[judgment["id"]] = [
                    result["metadata"]["eval_id"] for result in results
                ]
            mode_results.append(
                {
                    "name": name,
                    "metrics": calculate_metrics(golden, rankings, args.top_k),
                    "latency_ms": latency_summary(latencies),
                    "rankings": rankings,
                }
            )

    result = {
        "schema_version": 1,
        "provenance": provenance(
            config["embedding"]["model"],
            config["embedding"]["provider"],
            corpus_hash(corpus),
        ),
        "query_count": len(golden),
        "top_k": args.top_k,
        "modes": mode_results,
        "skipped_modes": skipped_modes,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    args.report.write_text(render_markdown(result), encoding="utf-8")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/config.json")
    parser.add_argument("--corpus", type=Path, default=ROOT / "evaluation/corpus.json")
    parser.add_argument(
        "--golden", type=Path, default=ROOT / "evaluation/golden_queries.json"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "evaluation/results/latest.json"
    )
    parser.add_argument(
        "--report", type=Path, default=ROOT / "evaluation/results/latest.md"
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--include-reranker", action="store_true")
    args = parser.parse_args()
    if args.top_k <= 0:
        parser.error("--top-k must be positive")
    return args


if __name__ == "__main__":
    evaluation = evaluate(parse_args())
    print(render_markdown(evaluation))

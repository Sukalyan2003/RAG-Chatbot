"""Offline tests for the hiatus-track retrieval evaluation."""

import json
from pathlib import Path

import pytest

from src.evaluation.retrieval_eval import (
    calculate_metrics,
    corpus_hash,
    latency_summary,
    load_dataset,
    render_markdown,
    validate_dataset,
)


ROOT = Path(__file__).resolve().parents[1]


def test_checked_in_evaluation_dataset_is_valid():
    corpus, golden = load_dataset(
        ROOT / "evaluation/corpus.json",
        ROOT / "evaluation/golden_queries.json",
    )

    assert len(corpus) == 12
    assert len(golden) == 18
    assert len(corpus_hash(corpus)) == 64


@pytest.mark.parametrize(
    "corpus,golden,match",
    [
        (
            [{"id": "a", "content": "one"}, {"id": "a", "content": "two"}],
            [{"id": "q", "query": "one?", "relevant_ids": ["a"]}],
            "duplicate",
        ),
        (
            [{"id": "a", "content": "one"}],
            [{"id": "q", "query": "one?", "relevant_ids": ["missing"]}],
            "unknown",
        ),
        (
            [{"id": "a", "content": "one"}],
            [
                {"id": "q", "query": "one?", "relevant_ids": ["a"]},
                {"id": "q", "query": "again?", "relevant_ids": ["a"]},
            ],
            "duplicate",
        ),
    ],
)
def test_dataset_validation_rejects_invalid_identifiers(corpus, golden, match):
    with pytest.raises(ValueError, match=match):
        validate_dataset(corpus, golden)


def test_metrics_have_known_values():
    judgments = [
        {"id": "q1", "relevant_ids": ["a"]},
        {"id": "q2", "relevant_ids": ["b", "c"]},
        {"id": "q3", "relevant_ids": ["d"]},
    ]
    rankings = {
        "q1": ["x", "a"],
        "q2": ["b", "z", "c"],
        "q3": ["x", "y", "z"],
    }

    metrics = calculate_metrics(judgments, rankings, k=3)

    assert metrics["hit_rate@3"] == pytest.approx(2 / 3)
    assert metrics["recall@3"] == pytest.approx(2 / 3)
    assert metrics["mrr"] == pytest.approx(0.5)


def test_report_shape_and_latency_summary():
    result = {
        "provenance": {
            "model": "test-model",
            "provider": "test-provider",
            "corpus_sha256": "a" * 64,
        },
        "query_count": 2,
        "top_k": 3,
        "modes": [
            {
                "name": "dense",
                "metrics": {"hit_rate@3": 0.5, "recall@3": 0.5, "mrr": 0.25},
                "latency_ms": latency_summary([1.0, 2.0, 3.0]),
            }
        ],
    }

    report = render_markdown(result)

    assert "| dense | 0.500 | 0.500 | 0.250 |" in report
    assert "do not establish general retrieval quality" in report
    assert json.loads(json.dumps(result)) == result
    assert 'P50 ms' in report
    assert latency_summary([1.0, 2.0, 3.0])['p50_ms'] == 2.0


def test_no_answer_metrics_do_not_inflate_or_dilute_answerable_recall():
    judgments = [
        {'id': 'a', 'relevant_ids': ['document']},
        {'id': 'b', 'relevant_ids': [], 'answerable': False},
        {'id': 'c', 'relevant_ids': [], 'answerable': False},
    ]
    metrics = calculate_metrics(judgments, {'a': ['document'], 'b': [], 'c': ['irrelevant']}, 3)
    assert metrics['recall@3'] == 1.0
    assert metrics['no_answer_abstention_rate'] == 0.5
    assert metrics['no_answer_false_hit_rate'] == 0.5


@pytest.mark.parametrize('query', [
    {'id': 'q', 'query': 'missing', 'relevant_ids': []},
    {'id': 'q', 'query': 'missing', 'relevant_ids': ['a'], 'answerable': False},
    {'id': 'q', 'query': 'missing', 'relevant_ids': [], 'answerable': 'false'},
])
def test_no_answer_labels_must_be_explicit_and_consistent(query):
    with pytest.raises(ValueError):
        validate_dataset([{'id': 'a', 'content': 'example'}], [query])


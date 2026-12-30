"""Regression coverage for the measured path and its evidence artifacts."""

import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

from src.evaluation.retrieval_eval import load_dataset

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('eval_lexical', ROOT / 'scripts/eval_lexical.py')
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)


def test_new_fixture_labels_validate_and_cover_failure_categories():
    corpus, queries = load_dataset(ROOT / 'evaluation/lexical/corpus.json',
                                   ROOT / 'evaluation/lexical/queries.json')
    assert len(corpus) == 20
    assert len(queries) == 32
    assert sum(query.get('answerable') is False for query in queries) == 8
    assert {'paraphrase', 'topical-no-answer', 'obsolete-distractor', 'multiple-sources'} <= {
        query['category'] for query in queries
    }


def test_repeated_benchmark_measures_actual_search_and_checks_quotes(tmp_path):
    corpus = [{'id': '../untrusted-id', 'content': '# Example\nCobalt journal.'}]
    queries = [{'id': 'q1', 'query': 'cobalt', 'relevant_ids': ['../untrusted-id']},
               {'id': 'q2', 'query': 'quasarzebra', 'relevant_ids': [], 'answerable': False}]
    report = evaluation.run_benchmark(corpus, queries, tmp_path / 'fixture', 3, 2, 101)
    assert report['metrics']['recall@3'] == 1
    assert report['metrics']['no_answer_abstention_rate'] == 1
    assert report['citation_checks'] == {'checked_passages': 1, 'exact_source_matches': 1}
    assert len(report['warm_samples']) == 4
    assert report['rankings']['q1'] == ['../untrusted-id']
    assert list((tmp_path / 'fixture/notes').iterdir())[0].name == '0000-note.md'
    assert report['method']['model_calls'] == 0
    assert 'P50 ms' in evaluation.render_report(report)
    hit = copy.deepcopy(report['raw_results']['q1']['matches'][0])
    hit['content'] = 'Invented quotation'
    with pytest.raises(AssertionError, match='exact source substring'):
        evaluation.validate_quotes([hit], {'0000-note.md': corpus[0]['content'].encode()})


def test_benchmark_runs_without_packages_or_network_and_preserves_reports(tmp_path):
    output = tmp_path / 'result.json'
    report = tmp_path / 'result.md'
    code = (
        "import socket,runpy;socket.socket=lambda *a,**k: (_ for _ in ()).throw(AssertionError('network'));"
        f"runpy.run_path({str(ROOT / 'scripts/eval_lexical.py')!r},run_name='__main__')"
    )
    args = [sys.executable, '-S', '-c', code, '--output', str(output), '--report', str(report), '--repeats', '1']
    result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    parsed = json.loads(output.read_text())
    assert parsed['query_count'] == 32
    assert parsed['method']['network_calls'] == 0
    before = output.read_bytes()
    repeated = subprocess.run(args, cwd=ROOT, capture_output=True, text=True)
    assert repeated.returncode == 2
    assert output.read_bytes() == before


def test_rejected_queries_are_not_dropped_or_credited_as_abstentions(tmp_path):
    corpus = [{'id': 'a', 'content': 'Cobalt journal.'}]
    queries = [
        {'id': 'ok', 'query': 'cobalt', 'relevant_ids': ['a']},
        {'id': 'rejected-positive', 'query': 'too long ' * 200, 'relevant_ids': ['a']},
        {'id': 'rejected-negative', 'query': 'too long ' * 200, 'relevant_ids': [], 'answerable': False},
        {'id': 'negative', 'query': 'quasarzebra', 'relevant_ids': [], 'answerable': False},
    ]
    result = evaluation.run_benchmark(corpus, queries, tmp_path / 'fixture', 3, 1, 101)
    assert result['query_count'] == 4
    assert result['query_failure_count'] == 2
    assert result['metrics']['recall@3'] == 0.5
    assert result['metrics']['no_answer_abstention_rate'] == 1.0
    assert result['raw_results']['rejected-positive']['error']
    assert not result['raw_results']['negative']['error']

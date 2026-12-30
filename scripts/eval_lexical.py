#!/usr/bin/env python3
"""Measure the actual model-free search path on explicitly labelled fixtures."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
import random
import re
import sqlite3
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.lexical_search import LexicalIndex, SourceProfile
from src.evaluation.retrieval_eval import (
    calculate_metrics, corpus_hash, latency_summary, load_dataset, provenance,
)


def materialize(corpus: list[dict], workspace: Path) -> tuple[Path, dict]:
    """Create a fresh synthetic/public fixture workspace, never replace a folder."""
    workspace.mkdir(parents=True, exist_ok=False)
    notes = workspace / 'notes'
    notes.mkdir()
    mapping = {}
    for number, item in enumerate(corpus):
        slug = item['id'] if re.fullmatch(r'[A-Za-z0-9_-]{1,80}', item['id']) else 'note'
        filename = f'{number:04d}-{slug}.md'
        (notes / filename).write_text(item['content'], encoding='utf-8')
        mapping[filename] = item['id']
    return notes, mapping


def validate_quotes(hits: list[dict], sources: dict[str, bytes]) -> None:
    """Check every returned version/span against the materialized source bytes."""
    for hit in hits:
        raw = sources[hit['source']]
        text = raw.decode('utf-8')
        if hit['version_sha256'] != hashlib.sha256(raw).hexdigest():
            raise AssertionError('Citation source digest differs')
        if hit['content'] != text[hit['start_char']:hit['end_char']]:
            raise AssertionError('Citation is not the exact source substring')
        if hit['start_line'] != text.count('\n', 0, hit['start_char']) + 1:
            raise AssertionError('Citation start line differs')
        if hit['end_line'] != text.count('\n', 0, hit['end_char'] - 1) + 1:
            raise AssertionError('Citation end line differs')


def run_benchmark(corpus: list[dict], queries: list[dict], workspace: Path,
                  k: int, repeats: int, seed: int, metadata: dict | None = None) -> dict:
    notes, mapping = materialize(corpus, workspace)
    profile = SourceProfile(notes)
    started = time.perf_counter()
    index = LexicalIndex(workspace / 'index.sqlite3', profile)
    try:
        sync = index.sync()
    finally:
        index.close()
    build_ms = (time.perf_counter() - started) * 1000
    sources = {name: (notes / name).read_bytes() for name in mapping}
    index = LexicalIndex(workspace / 'index.sqlite3', profile)
    rankings = {}
    raw_results = {}
    first_times = []
    warm_times = []
    warm_samples = []
    citation_count = 0
    query_failures = {}
    def search_query(query):
        try:
            return index.search(query['query'], k), None
        except ValueError as error:
            # Preserve the actual application's rejection as an execution
            # failure; never rewrite/drop benchmark queries to improve scores.
            return [], str(error)
    try:
        for query in queries:
            started = time.perf_counter()
            hits, error = search_query(query)
            elapsed = (time.perf_counter() - started) * 1000
            first_times.append(elapsed)
            validate_quotes(hits, sources)
            citation_count += len(hits)
            rankings[query['id']] = [mapping[hit['source']] for hit in hits]
            raw_results[query['id']] = {'first_pass_ms': elapsed, 'matches': hits, 'error': error}
            if error is not None:
                query_failures[query['id']] = error
        generator = random.Random(seed)
        for repeat in range(repeats):
            ordered = list(queries)
            generator.shuffle(ordered)
            for query in ordered:
                started = time.perf_counter()
                hits, error = search_query(query)
                elapsed = (time.perf_counter() - started) * 1000
                if [mapping[hit['source']] for hit in hits] != rankings[query['id']]:
                    raise AssertionError('Ranking changed during repeated queries')
                if error != query_failures.get(query['id']):
                    raise AssertionError('Query failure state changed during repeated queries')
                warm_times.append(elapsed)
                warm_samples.append({'repeat': repeat + 1, 'query_id': query['id'], 'ms': elapsed})
        # Failed answerable cases count as misses. Failed no-answer cases must
        # not be credited as correct abstentions.
        metric_queries = [query for query in queries
                          if query['relevant_ids'] or query['id'] not in query_failures]
        groups = {}
        for category in sorted({query.get('category', 'uncategorized') for query in queries}):
            selected = [query for query in queries if query.get('category', 'uncategorized') == category]
            groups[category] = {'query_count': len(selected),
                                'failure_count': sum(query['id'] in query_failures for query in selected),
                                'metrics': calculate_metrics([query for query in selected if query in metric_queries], rankings, k)}
        processor = platform.processor()
        if not processor and Path('/proc/cpuinfo').is_file():
            processor = next((line.split(':', 1)[1].strip() for line in
                              Path('/proc/cpuinfo').read_text().splitlines()
                              if line.startswith('model name')), 'unknown')
        return {
            'schema_version': 1,
            'provenance': {**provenance('none', 'sqlite-fts5', corpus_hash(corpus)),
                           'sqlite': sqlite3.sqlite_version, 'machine': platform.machine(),
                           'processor': processor,
                           'logical_cpus': os.cpu_count(),
                           'search_code_sha256': hashlib.sha256(
                               (ROOT / 'src/core/lexical_search.py').read_bytes()).hexdigest(),
                           'query_sha256': corpus_hash(queries)},
            'fixture_label': (metadata or {}).get('label', 'Controlled synthetic regression; labels authored with the fixture, not independent human evaluation'),
            'dataset': metadata or {'kind': 'controlled-synthetic'},
            'method': {'top_k_passages': k, 'warm_repeats': repeats, 'shuffle_seed': seed,
                       'first_pass': 'Fresh SQLite connection after indexing; OS caches not cleared',
                       'timed_path': 'LexicalIndex.search with the unchanged input query, including input validation; excludes quote validation, rendering and generation',
                       'index_policy': 'Current files only, default profile, BM25 FTS5 unicode61',
                       'index_storage': ('WSL Windows-mounted workspace' if str(workspace.resolve()).startswith('/mnt/')
                                         else 'Local temporary filesystem' if str(workspace.resolve()).startswith('/tmp/')
                                         else 'Explicit local workspace'),
                       'model_calls': 0, 'network_calls': 0},
            'corpus_count': len(corpus), 'chunk_count': sync['chunks'],
            'query_count': len(queries),
            'answerable_count': sum(bool(query['relevant_ids']) for query in queries),
            'no_answer_count': sum(not query['relevant_ids'] for query in queries),
            'query_failure_count': len(query_failures), 'query_failures': query_failures,
            'index_build_ms': build_ms,
            'first_pass_latency_ms': latency_summary(first_times),
            'warm_latency_ms': latency_summary(warm_times),
            'metrics': calculate_metrics(metric_queries, rankings, k),
            'citation_checks': {'checked_passages': citation_count, 'exact_source_matches': citation_count},
            'subgroups': groups, 'rankings': rankings, 'queries': queries,
            'raw_results': raw_results, 'warm_samples': warm_samples,
        }
    finally:
        index.close()


def render_report(result: dict) -> str:
    k = result['method']['top_k_passages']
    metrics = result['metrics']
    warm = result['warm_latency_ms']
    first = result['first_pass_latency_ms']
    dataset = result.get('dataset', {'kind': 'controlled-synthetic'})
    lines = [
        '# Model-free lexical retrieval evaluation', '', result['fixture_label'] + '.', '',
        f"- Corpus: **{result['corpus_count']} files / {result['chunk_count']} passages**.",
        f"- Queries: **{result['query_count']}** ({result['answerable_count']} answerable; {result['no_answer_count']} deliberately unanswered).",
        f"- Top k: **{k} passages**; warm repeats: **{result['method']['warm_repeats']}**; seed: {result['method']['shuffle_seed']}.",
        f"- Models: none. Network: none. SQLite: {result['provenance']['sqlite']}.",
        f"- Execution failures: **{result.get('query_failure_count', 0)}**; failed answerable cases count as retrieval misses.",
        f"- Index build: {result['index_build_ms']:.3f} ms.", '',
        '| Hit Rate@k | Recall@k | MRR | No-answer false-hit rate |',
        '|---:|---:|---:|---:|',
        f"| {metrics[f'hit_rate@{k}']:.3f} | {metrics[f'recall@{k}']:.3f} | {metrics['mrr']:.3f} | "
        + (f"{metrics['no_answer_false_hit_rate']:.3f}" if 'no_answer_false_hit_rate' in metrics else 'not measured') + ' |', '',
        '| Search timing | P50 ms | P95 ms | Mean ms |', '|---|---:|---:|---:|',
        f"| First pass after reopen | {first['p50_ms']:.3f} | {first['p95_ms']:.3f} | {first['mean_ms']:.3f} |",
        f"| Repeated warm queries | {warm['p50_ms']:.3f} | {warm['p95_ms']:.3f} | {warm['mean_ms']:.3f} |", '',
        'Recall/Hit Rate/MRR include answerable queries only. No-answer cases are',
        'scored separately: a false hit means a passage was returned for a question',
        'the fixture cannot answer. It is not a generated false answer.', '',
        'No-answer rates exclude execution failures, which are recorded separately.', '',
        '## Subgroups', '', '| Category | Queries | Recall@k | No-answer false-hit rate |',
        '|---|---:|---:|---:|',
    ]
    for name, group in result['subgroups'].items():
        recall = f"{group['metrics'][f'recall@{k}']:.3f}" if 'no_answer_false_hit_rate' not in group['metrics'] else '—'
        false_hits = f"{group['metrics']['no_answer_false_hit_rate']:.3f}" if 'no_answer_false_hit_rate' in group['metrics'] else '—'
        lines.append(f"| {name} | {group['query_count']} | {recall} | {false_hits} |")
    checks = result['citation_checks']
    label_limit = ('Public document-relevance labels are evaluated at the returned passage positions;'
                   if dataset.get('kind') == 'public-beir'
                   else 'Fixtures and labels are not independent held-out human judgments.')
    retrieval_limit = ('This public split contains no explicit no-answer cases; use the controlled fixture to inspect abstention failures.'
                       if dataset.get('kind') == 'public-beir'
                       else 'Paraphrases and topical unanswered questions deliberately expose those limits.')
    lines += ['', '## Interpretation and limits', '',
              f"All {checks['checked_passages']} returned first-pass passages matched their exact file digest, character span and line locators.",
              'Keyword ranking does not understand truth, obsolete policy, negation or',
              'whether a matching passage contains the requested answer.', retrieval_limit,
              'No generated answer, model-backed RAG quality or general benchmark',
              'performance across arbitrary domains is established here.', label_limit,
              'multiple passages from one document can occupy the result slots.' if dataset.get('kind') == 'public-beir' else '',
              'No private documents were used.', '',
              result['method']['first_pass'] + '.', result['method']['timed_path'] + '.',
              'Only timings within this run share conditions; compare no speedup with',
              'the historical model-backed dense/hybrid report.', '',
              f"Corpus SHA-256: `{result['provenance']['corpus_sha256']}`.",
              f"Query SHA-256: `{result['provenance']['query_sha256']}`.",
              f"Search code SHA-256: `{result['provenance']['search_code_sha256']}`.", '']
    if dataset.get('kind') == 'public-beir':
        lines += ['## Public-data attribution', '',
                  f"Dataset: [{dataset['name']}]({dataset['source_url']}), split `{dataset['split']}`.",
                  f"Archive SHA-256: `{dataset['archive_sha256']}`.",
                  'SciFact: Wadden et al., *Fact or Fiction: Verifying Scientific Claims* (2020).',
                  'BEIR: Thakur et al., *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models* (2021).',
                  f"Original [claims/abstract licensing]({dataset['license_url']}): CC BY 4.0 for claims/evidence annotations; ODC-By 1.0 for abstracts.",
                  'Corpus text, claims and quotations are not redistributed in this report.',
                  'This custom FTS5/chunking/query-validation run is not the standard BEIR',
                  'document-ranking pipeline and must not be presented as a leaderboard score.', '']
    return '\n'.join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, default=ROOT / 'evaluation/lexical/corpus.json')
    parser.add_argument('--queries', type=Path, default=ROOT / 'evaluation/lexical/queries.json')
    parser.add_argument('--output', type=Path, required=True, help='New JSON report path (never overwrite)')
    parser.add_argument('--report', type=Path, required=True, help='New Markdown report path (never overwrite)')
    parser.add_argument('--workspace', type=Path, help='Optional new fixture folder to retain for the local walkthrough')
    parser.add_argument('--k', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--seed', type=int, default=101)
    args = parser.parse_args()
    if not 1 <= args.k <= 50 or not 1 <= args.repeats <= 100:
        parser.error('--k must be 1–50 and --repeats 1–100')
    if args.output.resolve() == args.report.resolve() or args.output.exists() or args.report.exists():
        parser.error('Choose separate new report paths; existing reports are preserved')
    corpus, queries = load_dataset(args.corpus, args.queries)
    if args.workspace:
        result = run_benchmark(corpus, queries, args.workspace, args.k, args.repeats, args.seed)
    else:
        with tempfile.TemporaryDirectory(prefix='rag-lexical-eval-') as temporary:
            result = run_benchmark(corpus, queries, Path(temporary) / 'fixture', args.k, args.repeats, args.seed)
    for path in [args.output, args.report]:
        path.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    with args.report.open('x', encoding='utf-8') as stream:
        stream.write(render_report(result))
    print(render_report(result))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

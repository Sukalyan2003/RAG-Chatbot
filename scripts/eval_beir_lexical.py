#!/usr/bin/env python3
"""Evaluate the unchanged lexical path on a checksum-pinned BEIR SciFact archive.

Reads data only. Does not download/execute remote code or load model weights.
Corpus, claims and quotations stay outside the exported summary.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from eval_lexical import run_benchmark, render_report
from src.evaluation.retrieval_eval import validate_dataset

ARCHIVE_URL = 'https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip'
ARCHIVE_MD5 = '5f7d1de60b170fc8027bb7898e2efca1'
LICENSE_URL = 'https://github.com/allenai/scifact/blob/master/LICENSE.md'


def load_archive(path: Path, expected_md5: str = ARCHIVE_MD5) -> tuple[list, list, dict]:
    if path.stat().st_size > 25_000_000:
        raise ValueError('Archive exceeds size limit')
    raw = path.read_bytes()
    if hashlib.md5(raw).hexdigest() != expected_md5:
        raise ValueError('Archive checksum differs from the selected BEIR revision')
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        def read(member):
            info = archive.getinfo(member)
            if info.file_size > 30_000_000 or info.flag_bits & 1:
                raise ValueError('Unexpected encrypted/oversized dataset member')
            return archive.read(info).decode('utf-8')
        documents = [json.loads(line) for line in read('scifact/corpus.jsonl').splitlines() if line]
        all_queries = [json.loads(line) for line in read('scifact/queries.jsonl').splitlines() if line]
        corpus = [{'id': str(row['_id']), 'title': row['title'],
                   'content': f"# {row['title']}\n{row['text']}"} for row in documents]
        query_map = {str(row['_id']): row['text'] for row in all_queries}
        if len(query_map) != len(all_queries):
            raise ValueError('Duplicate query identifiers')
        qrels = {}
        judged_ids = set()
        for row in csv.DictReader(io.StringIO(read('scifact/qrels/test.tsv')), delimiter='\t'):
            query_id = row['query-id']
            judged_ids.add(query_id)
            if int(row['score']) > 0:
                qrels.setdefault(query_id, set()).add(row['corpus-id'])
        if set(qrels) != judged_ids:
            raise ValueError('Missing positive qrels; unjudged is not an explicit no-answer label')
        queries = [{'id': query_id, 'query': query_map[query_id],
                    'relevant_ids': sorted(qrels[query_id]), 'category': 'public-test-qrels'}
                   for query_id in sorted(qrels)]
    validate_dataset(corpus, queries)
    metadata = {
        'kind': 'public-beir', 'name': 'BEIR SciFact', 'split': 'test',
        'label': 'Public BEIR SciFact test document-relevance evaluation; custom passage-ranking pipeline',
        'source_url': 'https://github.com/beir-cellar/beir',
        'archive_url': ARCHIVE_URL, 'archive_md5': hashlib.md5(raw).hexdigest(),
        'archive_sha256': hashlib.sha256(raw).hexdigest(), 'license_url': LICENSE_URL,
        'corpus_license': 'ODC-By 1.0', 'claims_annotations_license': 'CC BY 4.0',
        'preprocessing': 'Title as one Markdown heading, newline, abstract text; default 1200-character chunks / 200-character overlap',
        'selection': 'All corpus documents and all query IDs in test qrels; no score-dependent sampling',
    }
    return corpus, queries, metadata


def export_summary(result: dict) -> dict:
    """Keep rankings/timings/version locators without redistributing source prose."""
    result.pop('queries', None)
    for value in result['raw_results'].values():
        for hit in value['matches']:
            for field in ['content', 'heading', 'wikilinks']:
                hit.pop(field, None)
    result['export_policy'] = 'No corpus/claim/quotation prose; document/query IDs, rankings, timings and source hashes/spans only'
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--k', type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.k <= 50 or not 1 <= args.repeats <= 100:
        parser.error('k must be 1–50; repeats must be 1–100')
    if args.output.resolve() == args.report.resolve() or args.output.exists() or args.report.exists():
        parser.error('Choose distinct new report paths; existing results are preserved')
    corpus, queries, metadata = load_archive(args.archive)
    with tempfile.TemporaryDirectory(prefix='rag-public-lexical-') as temporary:
        result = run_benchmark(corpus, queries, Path(temporary) / 'fixture', args.k,
                               args.repeats, 101, metadata=metadata)
    result = export_summary(result)
    for path in [args.output, args.report]:
        path.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')
    with args.report.open('x', encoding='utf-8') as stream:
        stream.write(render_report(result))
    print(render_report(result))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

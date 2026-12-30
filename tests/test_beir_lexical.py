"""Fixture-only tests for public-data conversion; no dataset download in CI."""

import hashlib
import importlib.util
import json
from pathlib import Path
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('eval_beir_lexical', ROOT / 'scripts/eval_beir_lexical.py')
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)


def make_archive(path, qrels='query-id\tcorpus-id\tscore\nq\td\t1\n'):
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('scifact/corpus.jsonl', json.dumps({'_id': 'd', 'title': 'Example', 'text': 'Synthetic paper.'}))
        archive.writestr('scifact/queries.jsonl', json.dumps({'_id': 'q', 'text': 'Synthetic query'}))
        archive.writestr('scifact/qrels/test.tsv', qrels)
        archive.writestr('../must-not-extract.txt', 'Untrusted archive member')
    return hashlib.md5(path.read_bytes()).hexdigest()


def test_archive_conversion_uses_all_qrels_without_extracting_members(tmp_path):
    path = tmp_path / 'dataset.zip'
    digest = make_archive(path)
    corpus, queries, metadata = evaluation.load_archive(path, expected_md5=digest)
    assert corpus[0]['content'] == '# Example\nSynthetic paper.'
    assert queries == [{'id': 'q', 'query': 'Synthetic query', 'relevant_ids': ['d'], 'category': 'public-test-qrels'}]
    assert metadata['kind'] == 'public-beir'
    assert metadata['corpus_license'] == 'ODC-By 1.0'
    assert list(tmp_path.iterdir()) == [path]
    with pytest.raises(ValueError, match='checksum differs'):
        evaluation.load_archive(path, expected_md5='wrong')


def test_missing_positive_labels_are_not_misrepresented_as_no_answer(tmp_path):
    path = tmp_path / 'dataset.zip'
    digest = make_archive(path, 'query-id\tcorpus-id\tscore\nq\td\t0\n')
    with pytest.raises(ValueError, match='unjudged'):
        evaluation.load_archive(path, expected_md5=digest)


def test_public_export_keeps_provenance_without_source_prose():
    result = {'queries': [{'query': 'source claim'}],
              'raw_results': {'q': {'first_pass_ms': 1, 'matches': [
                  {'content': 'source abstract', 'heading': 'title', 'wikilinks': [],
                   'version_sha256': 'a' * 64, 'start_char': 0, 'end_char': 15}
              ]}}, 'rankings': {'q': ['d']}}
    exported = evaluation.export_summary(result)
    serialized = json.dumps(exported)
    assert 'source claim' not in serialized and 'source abstract' not in serialized
    assert exported['rankings'] == {'q': ['d']}
    assert exported['raw_results']['q']['matches'][0]['version_sha256'] == 'a' * 64

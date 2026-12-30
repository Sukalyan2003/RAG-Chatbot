"""Current-file retrieval contracts; synthetic sources, no models or network."""

import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from unittest.mock import patch

import pytest

from src.core.lexical_search import LexicalIndex, SourceProfile, text_chunks


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def source(tmp_path):
    folder = tmp_path / 'synthetic-notes'
    folder.mkdir()
    (folder / 'storage.md').write_text(
        '---\naliases: [InventedAlias]\ntags: [example]\n---\n'
        '# Storage\nA cobalt journal retains source revisions. See [[Retrieval#Ranking|the ranker]].\n'
        '## Recovery\nSQLite is authoritative when the vector cache is missing.\n', encoding='utf-8'
    )
    return folder


def open_index(tmp_path, source, **kwargs):
    return LexicalIndex(tmp_path / 'index.sqlite3', SourceProfile(source, **kwargs))


def test_search_quotes_source_with_exact_version_spans_and_reopens(tmp_path, source):
    path = source / 'storage.md'
    original = path.read_bytes()
    index = open_index(tmp_path, source)
    try:
        assert index.sync()['files'] == 1
        hit = index.search('cobalt journal')[0]
        assert hit['source'] == 'storage.md'
        assert hit['version_sha256'] == hashlib.sha256(original).hexdigest()
        assert hit['content'] == original.decode()[hit['start_char']:hit['end_char']]
        assert hit['start_line'] == 5
        assert hit['heading'] == 'Storage'
        assert hit['wikilinks'] == ['Retrieval#Ranking|the ranker']
        assert not index.search('InventedAlias')  # Frontmatter is not prose.
    finally:
        index.close()
    reloaded = open_index(tmp_path, source)
    try:
        assert reloaded.search('cobalt')[0]['chunk_id'] == hit['chunk_id']
        assert reloaded.snapshot()['files'] == 1
    finally:
        reloaded.close()
    assert path.read_bytes() == original


def test_refresh_drops_changed_deleted_and_renamed_versions(tmp_path, source):
    index = open_index(tmp_path, source)
    try:
        index.sync()
        old = index.search('cobalt')[0]
        (source / 'storage.md').write_text('# New\nAmber replaces the old journal.\n')
        index.sync()
        assert not index.search('cobalt')
        current = index.search('amber')[0]
        assert current['chunk_id'] != old['chunk_id']
        assert index.connection.execute('SELECT count(DISTINCT version) FROM chunks').fetchone()[0] == 1
        (source / 'storage.md').rename(source / 'renamed.md')
        index.sync()
        assert index.search('amber')[0]['source'] == 'renamed.md'
        (source / 'renamed.md').unlink()
        assert index.sync()['files'] == 0
        assert not index.search('amber')
    finally:
        index.close()


def test_prunes_hidden_generated_excluded_and_symlinked_content(tmp_path, source):
    outside = tmp_path / 'outside'
    outside.mkdir()
    (outside / 'external.md').write_text('ExternalForbidden')
    (source / 'linked.md').symlink_to(outside / 'external.md')
    (source / 'linked-dir').symlink_to(outside, target_is_directory=True)
    for name in ['.git', '.obsidian', 'attachments', 'trash', 'node_modules', 'generated', 'private']:
        (source / name).mkdir()
        (source / name / 'must-not-read.md').write_text('ForbiddenContent')
    (source / '.hidden.md').write_text('ForbiddenContent')
    (source / 'allowed').mkdir()
    (source / 'allowed' / 'nested.txt').write_text('AllowedNested')
    index = open_index(tmp_path, source, exclude=('private/**',))
    original_read = index._read_source
    visited = []
    def checked_read(path):
        visited.append(path.relative_to(source).as_posix())
        return original_read(path)
    try:
        with patch.object(index, '_read_source', side_effect=checked_read):
            assert index.sync()['files'] == 2
        assert set(visited) == {'storage.md', 'allowed/nested.txt'}
        assert not index.search('ForbiddenContent ExternalForbidden')
        assert index.search('AllowedNested')[0]['source'] == 'allowed/nested.txt'
    finally:
        index.close()


@pytest.mark.parametrize('failure', ['invalid_utf8', 'too_large', 'read_error'])
def test_failed_refresh_preserves_prior_snapshot(tmp_path, source, failure):
    index = open_index(tmp_path, source, max_file_bytes=500)
    try:
        index.sync()
        snapshot = index.snapshot()
        original = index.search('cobalt')[0]
        (source / 'storage.md').write_text('New material awaiting successful refresh.')
        bad = source / 'z-bad.md'
        if failure == 'invalid_utf8':
            bad.write_bytes(b'\xff\xfe')
            expected = UnicodeError
        elif failure == 'too_large':
            bad.write_bytes(b'a' * 501)
            expected = ValueError
        else:
            bad.write_text('Unreadable')
            expected = PermissionError
        real_read = index._read_source
        def fail_read(path):
            if failure == 'read_error' and path == bad:
                raise PermissionError('Synthetic permission failure')
            return real_read(path)
        with patch.object(index, '_read_source', side_effect=fail_read), pytest.raises(expected):
            index.sync()
        assert index.snapshot() == snapshot
        assert index.search('cobalt')[0]['chunk_id'] == original['chunk_id']
    finally:
        index.close()


def test_database_write_failure_rolls_back_every_chunk(tmp_path, source):
    index = open_index(tmp_path, source)
    try:
        index.sync()
        snapshot = index.snapshot()
        (source / 'storage.md').write_text('Replacement')
        index.connection.executescript("""
            CREATE TRIGGER simulate_disk_failure BEFORE INSERT ON chunks BEGIN
                SELECT RAISE(ABORT, 'synthetic write failure');
            END;
        """)
        with pytest.raises(sqlite3.IntegrityError, match='synthetic write failure'):
            index.sync()
        assert index.snapshot() == snapshot
        assert index.search('cobalt')
    finally:
        index.close()


def test_unrelated_database_and_mismatched_profiles_are_not_modified(tmp_path, source):
    database = tmp_path / 'existing.sqlite3'
    with sqlite3.connect(database) as connection:
        connection.execute('CREATE TABLE unrelated (value TEXT)')
        connection.execute("INSERT INTO unrelated VALUES ('keep')")
    before = database.read_bytes()
    with pytest.raises(ValueError, match='not a lexical index'):
        LexicalIndex(database, SourceProfile(source))
    assert database.read_bytes() == before
    index = open_index(tmp_path, source)
    index.sync()
    index.close()
    before = (tmp_path / 'index.sqlite3').read_bytes()
    with pytest.raises(ValueError, match='profile differs'):
        open_index(tmp_path, source, exclude=('storage.md',))
    assert (tmp_path / 'index.sqlite3').read_bytes() == before


def test_no_false_matches_query_operators_and_unsynced_error(tmp_path, source):
    index = open_index(tmp_path, source)
    try:
        with pytest.raises(ValueError, match='not been synchronized'):
            index.search('cobalt')
        index.sync()
        assert not index.search('quasarzebra')
        assert not index.search('what is the')
        assert index.search('"cobalt" OR * NEAR(')[0]['source'] == 'storage.md'
        with pytest.raises(ValueError, match='input validation'):
            index.search('too long ' * 200)
        assert not index.search('<script>alert(1)</script>')  # searched as ordinary words
        for k in [0, 51]:
            with pytest.raises(ValueError, match='k must'):
                index.search('cobalt', k)
    finally:
        index.close()


def test_utf8_bom_crlf_and_overlap_keep_original_character_offsets(tmp_path, source):
    text = '\ufeff---\r\ntags: [skip]\r\n---\r\n# Unicode\r\n' + ('Café Ωmega passage.\r\n' * 20)
    (source / 'unicode.md').write_bytes(text.encode())
    index = open_index(tmp_path, source, chunk_chars=120, overlap_chars=20)
    try:
        index.sync()
        hits = [hit for hit in index.search('Ωmega', 50) if hit['source'] == 'unicode.md']
        assert len(hits) > 1
        for hit in hits:
            assert hit['content'] == text[hit['start_char']:hit['end_char']]
            assert hit['start_line'] == text.count('\n', 0, hit['start_char']) + 1
            assert hit['end_line'] == text.count('\n', 0, hit['end_char'] - 1) + 1
            assert 'tags:' not in hit['content']
        assert all(0 < len(hit['content']) <= 120 for hit in hits)
    finally:
        index.close()


def test_chunking_ignores_fenced_headings_and_rejects_bad_settings():
    text = '# Real\n```markdown\n# Fake\n```\nEnd.\n'
    assert list(text_chunks(text, 100, 10))[0]['heading'] == 'Real'
    with pytest.raises(ValueError):
        list(text_chunks(text, 10, 10))


def test_cli_is_model_free_and_json_is_clean_with_no_site_packages(tmp_path, source):
    index = tmp_path / 'isolated.sqlite3'
    code = (
        "import sys,socket; socket.socket=lambda *a,**k: (_ for _ in ()).throw(AssertionError('network')); "
        "from src.core.lexical_search import main; "
        "assert not any(x in sys.modules for x in ['numpy','faiss','requests','sentence_transformers']); "
        "raise SystemExit(main())"
    )
    args = [sys.executable, '-S', '-c', code, '--root', str(source), '--index', str(index),
            '--query', 'cobalt', '--sync', '--json']
    result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    output = json.loads(result.stdout)
    assert output['generated_answer'] is False
    assert output['matches'][0]['source'] == 'storage.md'
    invalid_args = args.copy()
    invalid_args[invalid_args.index('--query') + 1] = 'x' * 1001
    failed = subprocess.run(invalid_args, cwd=ROOT,
                            capture_output=True, text=True)
    assert failed.returncode == 2
    assert 'Search unavailable' in failed.stderr


def test_index_must_be_outside_source_root(tmp_path, source):
    with pytest.raises(ValueError, match='outside'):
        LexicalIndex(source / 'generated.sqlite3', SourceProfile(source))
    assert not (source / 'generated.sqlite3').exists()


def test_explicit_clear_removes_only_derived_content(tmp_path, source):
    original = (source / 'storage.md').read_bytes()
    index = open_index(tmp_path, source)
    try:
        index.sync()
        index.clear()
        assert index.snapshot() is None
        assert index.connection.execute('SELECT count(*) FROM chunks').fetchone()[0] == 0
        with pytest.raises(ValueError, match='not been synchronized'):
            index.search('cobalt')
        index.sync()
        assert index.search('cobalt')
    finally:
        index.close()
    assert (source / 'storage.md').read_bytes() == original


def test_same_folder_spelled_differently_reuses_the_index(tmp_path, source):
    """Real use: an index built from /mnt/c/users/... refused /mnt/c/Users/... (same folder)."""
    index = open_index(tmp_path, source)
    index.sync()
    index.close()
    alias = tmp_path / 'alias-of-notes'
    alias.symlink_to(source, target_is_directory=True)
    with sqlite3.connect(tmp_path / 'index.sqlite3') as connection:
        stored = json.loads(connection.execute("SELECT value FROM settings WHERE key='profile'").fetchone()[0])
        stored['root'] = str(alias)  # the stored spelling differs; the folder is the same
        connection.execute("UPDATE settings SET value=? WHERE key='profile'", (json.dumps(stored, sort_keys=True),))
    reopened = open_index(tmp_path, source)
    assert reopened.search('cobalt journal')
    reopened.close()
    other = tmp_path / 'other-notes'
    other.mkdir()
    with pytest.raises(ValueError, match='profile differs'):
        open_index(tmp_path, other)

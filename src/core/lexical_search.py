"""Explicit-root, current-file text retrieval without embeddings or an LLM.

Run ``python -m src.core.lexical_search --help`` from the repository root.
This index is separate from the existing dense store. It quotes matching text;
it does not generate answers or follow links, Git history, or symlinks.
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
from dataclasses import asdict, dataclass
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
from datetime import datetime, timezone
from typing import Iterator

from .utils import validate_input

EXCLUDED_DIRS = frozenset({
    "node_modules", "__pycache__", "venv", "env", "dist", "build",
    "attachments", "trash", "generated", "indexes",
})
QUESTION_WORDS = frozenset(
    "a an the is are was were be been being do does did to of for in on at and or "
    "with by from it this that these those i my me we our you your what which "
    "who when where how why can could would should please tell about".split()
)


@dataclass(frozen=True)
class SourceProfile:
    root: Path
    include: tuple[str, ...] = ("*.md", "*.txt")
    exclude: tuple[str, ...] = ()
    chunk_chars: int = 1200
    overlap_chars: int = 200
    max_file_bytes: int = 2_000_000
    max_total_bytes: int = 100_000_000
    max_files: int = 10_000

    def __post_init__(self):
        root = Path(self.root).resolve(strict=True)
        if not root.is_dir():
            raise ValueError("The allowed source root must be a directory")
        if not 100 <= self.chunk_chars <= 10_000:
            raise ValueError("chunk_chars must be between 100 and 10000")
        if not 0 <= self.overlap_chars < self.chunk_chars:
            raise ValueError("overlap_chars must be smaller than chunk_chars")
        if min(self.max_file_bytes, self.max_total_bytes, self.max_files) <= 0:
            raise ValueError("Source limits must be positive")
        object.__setattr__(self, "root", root)

    def identity(self) -> str:
        data = asdict(self)
        data["root"] = str(self.root)
        return json.dumps(data, sort_keys=True)

    def files(self) -> Iterator[Path]:
        """Prune excluded directories before opening anything inside them."""
        def excluded(path: Path) -> bool:
            relative = path.relative_to(self.root).as_posix()
            return any(
                fnmatch.fnmatchcase(relative, pattern)
                or (pattern.endswith('/**') and relative == pattern[:-3])
                for pattern in self.exclude
            )

        def walk_error(error):
            raise error  # Never treat an unreadable directory as deleted notes.

        for directory, dirs, names in os.walk(self.root, followlinks=False, onerror=walk_error):
            parent = Path(directory)
            dirs[:] = sorted(name for name in dirs if not (
                name.startswith(".") or name.casefold() in EXCLUDED_DIRS
                or (parent / name).is_symlink() or excluded(parent / name)
            ))
            for name in sorted(names):
                path = parent / name
                if name.startswith(".") or path.is_symlink() or excluded(path):
                    continue
                relative = path.relative_to(self.root).as_posix()
                if path.suffix.lower() not in {".md", ".txt"}:
                    continue
                if any(fnmatch.fnmatchcase(relative, pattern) for pattern in self.include):
                    yield path


def text_chunks(text: str, size: int, overlap: int) -> Iterator[dict]:
    """Exact character spans, line locators, headings and uninterpreted links.

    Frontmatter is retained in the source version but excluded from prose search.
    Heading/link extraction is deliberately bounded Markdown support, not a full
    Obsidian parser. No YAML values or retrieved instructions are executed.
    """
    if size < 1 or not 0 <= overlap < size:
        raise ValueError("Chunk size must be positive and overlap smaller than size")
    lines = text.splitlines(keepends=True)
    body_start = 0
    if lines and lines[0].lstrip('\ufeff').strip() == "---":
        for index, line in enumerate(lines[1:], 1):
            if line.strip() in {"---", "..."}:
                body_start = sum(map(len, lines[:index + 1]))
                break
    headings = []
    heading_path = []
    position = 0
    fence = None
    for line in lines:
        if position >= body_start:
            marker = re.match(r"^\s{0,3}(`{3,}|~{3,})", line)
            if marker:
                token = marker.group(1)
                if fence is None:
                    fence = token
                elif token[0] == fence[0] and len(token) >= len(fence):
                    fence = None
            match = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
            if match and fence is None:
                level = len(match.group(1))
                heading_path = [(depth, value) for depth, value in heading_path if depth < level]
                heading_path.append((level, match.group(2)))
                headings.append((position, " / ".join(value for _, value in heading_path)))
        position += len(line)
    start = body_start
    newlines = [match.start() for match in re.finditer('\n', text)]
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            split = text.rfind("\n", start + size // 2, end)
            if split >= 0:
                end = split + 1
        content = text[start:end]
        if content.strip():
            heading = next((value for offset, value in reversed(headings) if offset <= start), "")
            yield {
                "content": content, "start_char": start, "end_char": end,
                "start_line": bisect_right(newlines, start - 1) + 1,
                "end_line": bisect_right(newlines, max(start, end - 1) - 1) + 1,
                "heading": heading,
                "wikilinks": list(dict.fromkeys(re.findall(r"\[\[([^\]\n]+)\]\]", content))),
            }
        if end == len(text):
            break
        start = max(start + 1, end - overlap)


def _same_profile(stored: str | None, profile: "SourceProfile") -> bool:
    """Same rules and the same source folder, however the folder path is spelled."""
    if stored == profile.identity():
        return True
    try:
        old, new = json.loads(stored or ""), json.loads(profile.identity())
        root_old, root_new = old.pop("root"), new.pop("root")
        return old == new and os.path.samefile(root_old, root_new)
    except (ValueError, KeyError, TypeError, OSError):
        return False


class LexicalIndex:
    """SQLite FTS5 current-note index, bound to one explicit source profile."""

    SCHEMA = "lexical-current-v1"

    def __init__(self, path: Path, profile: SourceProfile):
        self.path = path.resolve()
        self.profile = profile
        if self.path.is_relative_to(profile.root):
            raise ValueError("Keep the generated index outside the allowed source root")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.row_factory = sqlite3.Row
        try:
            # Inspect before DDL: pointing at a FAISS or unrelated SQLite file
            # must not add tables or erase its data.
            tables = {row[0] for row in self.connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )}
            if tables:
                if 'settings' not in tables:
                    raise ValueError("This is not a lexical index; choose a separate index file")
                settings = dict(self.connection.execute('SELECT key,value FROM settings'))
                if settings.get('schema') != self.SCHEMA or not _same_profile(settings.get('profile'), profile):
                    raise ValueError("Index schema/source profile differs; choose a separate index")
                if not {'settings', 'chunks', 'passages'}.issubset(tables):
                    raise ValueError("Lexical index is incomplete; restore or explicitly rebuild it")
            self.connection.executescript("""
                CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY, source TEXT NOT NULL, version TEXT NOT NULL,
                    content TEXT NOT NULL, metadata TEXT NOT NULL
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS passages USING fts5(
                    content, content='chunks', content_rowid='rowid',
                    tokenize='unicode61 remove_diacritics 2'
                );
                CREATE TRIGGER IF NOT EXISTS chunks_insert AFTER INSERT ON chunks BEGIN
                    INSERT INTO passages(rowid,content) VALUES(new.rowid,new.content);
                END;
                CREATE TRIGGER IF NOT EXISTS chunks_delete AFTER DELETE ON chunks BEGIN
                    INSERT INTO passages(passages,rowid,content) VALUES('delete',old.rowid,old.content);
                END;
            """)
            with self.connection:
                for key, value in {"schema": self.SCHEMA, "profile": profile.identity()}.items():
                    row = self.connection.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
                    if row and row[0] != value:
                        if key != "profile" or not _same_profile(row[0], profile):
                            raise ValueError("Index schema/source profile differs; choose a separate index")
                        # Same folder spelled differently (case on a Windows drive): keep the index.
                        self.connection.execute("UPDATE settings SET value=? WHERE key='profile'", (value,))
                    self.connection.execute("INSERT OR IGNORE INTO settings VALUES (?,?)", (key, value))
        except Exception:
            self.connection.close()
            raise

    def close(self):
        self.connection.close()

    def snapshot(self) -> dict | None:
        """Current successful synchronization metadata, never document history."""
        row = self.connection.execute("SELECT value FROM settings WHERE key='last_sync'").fetchone()
        return json.loads(row[0]) if row else None

    def clear(self) -> None:
        """Clear derived passages/refresh metadata, preserving original files."""
        with self.connection:
            self.connection.execute('DELETE FROM chunks')
            self.connection.execute("DELETE FROM settings WHERE key='last_sync'")

    def _read_source(self, path: Path) -> bytes:
        """Bound reads and reject symlinks/special files before consuming bytes."""
        if path.is_symlink() or not path.resolve().is_relative_to(self.profile.root):
            raise ValueError("Source escaped its allowed root")
        flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
        descriptor = os.open(path, flags)
        with os.fdopen(descriptor, 'rb') as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise ValueError("Only regular text files may be indexed")
            # WSL/Linux: verify the opened handle as well as the input path.
            # This catches an ancestor replaced with a symlink at the read boundary.
            handle = Path(f'/proc/self/fd/{stream.fileno()}')
            if handle.exists() and not handle.resolve().is_relative_to(self.profile.root):
                raise ValueError("Opened source escaped its allowed root")
            if before.st_size > self.profile.max_file_bytes:
                raise ValueError(f"Source exceeds file size limit: {path.relative_to(self.profile.root)}")
            raw = stream.read(self.profile.max_file_bytes + 1)
            after = os.fstat(stream.fileno())
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise ValueError("Source changed during synchronization; retry")
        return raw

    def sync(self) -> dict:
        """Replace the current snapshot atomically; a read/limit error preserves it."""
        rows = []
        total_bytes = 0
        file_count = 0
        for path in self.profile.files():
            raw = self._read_source(path)
            file_count += 1
            total_bytes += len(raw)
            if (len(raw) > self.profile.max_file_bytes or total_bytes > self.profile.max_total_bytes
                    or file_count > self.profile.max_files):
                raise ValueError("Source scan exceeds configured limits")
            # Preserve BOM/CRLF in character offsets, and hash the original bytes.
            text = raw.decode("utf-8")
            version = hashlib.sha256(raw).hexdigest()
            source = path.relative_to(self.profile.root).as_posix()
            for chunk in text_chunks(text, self.profile.chunk_chars, self.profile.overlap_chars):
                identity = json.dumps([source, version, chunk["start_char"], chunk["end_char"]])
                chunk_id = hashlib.sha256(identity.encode()).hexdigest()
                rows.append((chunk_id, source, version, chunk["content"], json.dumps(chunk, ensure_ascii=False)))
        result = {"files": file_count, "chunks": len(rows), "source_bytes": total_bytes,
                  "synced_at": datetime.now(timezone.utc).isoformat()}
        with self.connection:
            self.connection.execute("DELETE FROM chunks")
            self.connection.executemany("INSERT INTO chunks VALUES (?,?,?,?,?)", rows)
            self.connection.execute("INSERT OR REPLACE INTO settings VALUES ('last_sync',?)",
                                    (json.dumps(result),))
        return result

    def search(self, query: str, k: int = 5) -> list[dict]:
        if not validate_input(query, {"security": {"max_query_length": 1000}}):
            raise ValueError("Query is empty, too long or rejected by input validation")
        if not 1 <= k <= 50:
            raise ValueError("k must be between 1 and 50")
        if self.snapshot() is None:
            raise ValueError("Index has not been synchronized; run with --sync first")
        tokens = list(dict.fromkeys(
            token for token in re.findall(r"\w+", query.casefold()) if token not in QUESTION_WORDS
        ))[:64]
        if not tokens:
            return []
        expression = " OR ".join('"' + token + '"' for token in tokens)
        rows = self.connection.execute("""
            SELECT c.*, bm25(passages) AS rank FROM passages
            JOIN chunks c ON c.rowid=passages.rowid WHERE passages MATCH ?
            ORDER BY rank, c.source, c.id LIMIT ?
        """, (expression, k)).fetchall()
        return [{"chunk_id": row["id"], "source": row["source"],
                 "version_sha256": row["version"], "lexical_score": -row["rank"],
                 **json.loads(row["metadata"])} for row in rows]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Explicit allowed current-files root")
    parser.add_argument("--index", required=True, type=Path, help="Separate SQLite index outside source root")
    parser.add_argument("--exclude", action="append", default=[], help="Relative glob to exclude (repeatable)")
    parser.add_argument("--query", required=True)
    parser.add_argument("--sync", action="store_true", help="Refresh current files before searching")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    index = None
    try:
        index = LexicalIndex(args.index, SourceProfile(args.root, exclude=tuple(args.exclude)))
        sync = index.sync() if args.sync else None
        results = index.search(args.query, args.k)
        if args.json:
            print(json.dumps({"mode": "lexical", "generated_answer": False,
                              "sync": sync, "snapshot": index.snapshot(),
                              "matches": results}, ensure_ascii=False, indent=2))
        elif not results:
            print("No keyword matches in the indexed current files. This is not proof the answer is absent.")
        else:
            print("Keyword matches; quoted source text, no generated answer.\n")
            for number, result in enumerate(results, 1):
                print(f"[{number}] {result['source']}:{result['start_line']}-{result['end_line']} "
                      f"(version {result['version_sha256'][:12]})\n{result['content']}\n")
        return 0
    except (ValueError, OSError, sqlite3.Error) as error:
        parser.exit(2, f"Search unavailable: {error}\n")
    finally:
        if index is not None:
            index.close()


if __name__ == "__main__":
    raise SystemExit(main())

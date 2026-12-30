"""Persistent vector-store abstractions for document chunks."""

from __future__ import annotations

import json
import logging
import os
import shutil
import sqlite3
import threading
from functools import wraps
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)


def _locked(method):
    """Streamlit runs each rerun on a new thread; serialize store use across them."""
    @wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapper


class VectorStore(ABC):
    """Storage contract used by ``EmbeddingManager``."""

    @abstractmethod
    def upsert(self, chunks: Sequence[Dict[str, Any]], embeddings: Any) -> None:
        """Insert or replace chunks and their vectors by chunk id."""

    @abstractmethod
    def delete(self, chunk_ids: Sequence[str]) -> int:
        """Delete chunks by id and return the number removed."""

    @abstractmethod
    def query(self, embedding: Any, k: int) -> List[Dict[str, Any]]:
        """Return the nearest chunks in descending score order."""

    @abstractmethod
    def save(self) -> None:
        """Flush the index to durable storage."""

    @abstractmethod
    def load(self) -> None:
        """Load or rebuild the index from durable storage."""

    @abstractmethod
    def count(self) -> int:
        """Return the number of stored chunks."""

    @abstractmethod
    def clear(self, delete_files: bool = False) -> None:
        """Clear stored chunks, optionally removing store files."""


class FaissVectorStore(VectorStore):
    """FAISS cosine index with SQLite metadata and recovery vectors.

    SQLite is authoritative. The vector blob stored beside each chunk allows a
    missing or inconsistent FAISS file to be rebuilt without re-embedding the
    source corpus.
    """

    SCHEMA_VERSION = 1

    def __init__(
        self,
        path: str,
        model_name: str,
        index_type: str = "flat",
        max_flat_vectors: int = 100_000,
    ):
        if index_type != "flat":
            # Ceiling: IVF/PQ needs a trained-index lifecycle and evaluation
            # dataset. Add that backend when corpus size exceeds this flat cap.
            raise ValueError("Only vector_store.index_type='flat' is currently supported")

        try:
            import faiss
        except ImportError as exc:
            raise ImportError(
                "faiss-cpu is required for vector_store.backend='faiss'"
            ) from exc

        self.faiss = faiss
        self.path = Path(path)
        self.db_path = self.path / "store.sqlite"
        self.index_path = self.path / "store.faiss"
        self.model_name = model_name
        self.index_type = index_type
        self.max_flat_vectors = max_flat_vectors
        self.connection: Optional[sqlite3.Connection] = None
        self.index = None
        self.dimension: Optional[int] = None
        self.compatibility_reset = False
        self._lock = threading.RLock()
        self._open()

    def _open(self) -> None:
        self.path.mkdir(parents=True, exist_ok=True)
        # One store is shared by a Streamlit session whose reruns use different
        # threads. The sqlite3 build is serialized (threadsafety 3) and _locked
        # keeps each operation whole, so cross-thread use is safe.
        self.connection = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.connection.execute("PRAGMA journal_mode = WAL")
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS store_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                vector_id INTEGER PRIMARY KEY AUTOINCREMENT,
                chunk_id TEXT NOT NULL UNIQUE,
                content_hash TEXT NOT NULL,
                content TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                embedding BLOB NOT NULL,
                dimension INTEGER NOT NULL
            )
            """
        )
        self.connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_chunks_content_hash "
            "ON chunks(content_hash)"
        )
        self.connection.commit()

        stored_schema = self._metadata("schema_version")
        stored_model = self._metadata("model_name")
        if stored_schema and int(stored_schema) != self.SCHEMA_VERSION:
            logger.warning(
                "Vector store schema %s does not match %s; rebuilding store",
                stored_schema,
                self.SCHEMA_VERSION,
            )
            self._reset_incompatible_store()
        elif stored_model and stored_model != self.model_name:
            logger.warning(
                "Vector store uses embedding model %r but configuration uses %r; "
                "backing up and resetting incompatible vectors",
                stored_model,
                self.model_name,
            )
            self._reset_incompatible_store()

        self._set_metadata("schema_version", str(self.SCHEMA_VERSION))
        self._set_metadata("model_name", self.model_name)
        stored_dim = self._metadata("dimension")
        self.dimension = int(stored_dim) if stored_dim else None
        self.load()

    def _ensure_open(self) -> None:
        if self.connection is None:
            self._open()

    def _metadata(self, key: str) -> Optional[str]:
        row = self.connection.execute(
            "SELECT value FROM store_metadata WHERE key = ?", (key,)
        ).fetchone()
        return row["value"] if row else None

    def _set_metadata(self, key: str, value: str) -> None:
        self.connection.execute(
            "INSERT INTO store_metadata(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )
        self.connection.commit()

    def _reset_incompatible_store(self) -> None:
        db_backup = self.db_path.with_suffix(".sqlite.incompatible.bak")
        index_backup = self.index_path.with_suffix(".faiss.incompatible.bak")
        if db_backup.exists() or index_backup.exists():
            raise RuntimeError(
                "Refusing to overwrite an existing incompatible vector-store backup"
            )

        backup_connection = sqlite3.connect(str(db_backup))
        try:
            self.connection.backup(backup_connection)
        finally:
            backup_connection.close()
        if self.index_path.exists():
            shutil.copy2(self.index_path, index_backup)

        self.connection.execute("DELETE FROM chunks")
        self.connection.execute("DELETE FROM store_metadata")
        self.connection.commit()
        self.compatibility_reset = True
        self.dimension = None
        self.index = None
        self._remove_index_file()

    @staticmethod
    def _matrix(values: Any) -> np.ndarray:
        matrix = np.asarray(values, dtype="float32")
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        if matrix.ndim != 2:
            raise ValueError("Embeddings must be a two-dimensional matrix")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("Zero-length embeddings cannot be indexed")
        return np.ascontiguousarray(matrix / norms)

    def _new_index(self, dimension: int):
        return self.faiss.IndexIDMap2(self.faiss.IndexFlatIP(dimension))

    @_locked
    def upsert(self, chunks: Sequence[Dict[str, Any]], embeddings: Any) -> None:
        self._ensure_open()
        if not chunks:
            return
        matrix = self._matrix(embeddings)
        if len(chunks) != matrix.shape[0]:
            raise ValueError("Chunk and embedding counts differ")
        if self.dimension is not None and matrix.shape[1] != self.dimension:
            raise ValueError(
                f"Embedding dimension {matrix.shape[1]} does not match store "
                f"dimension {self.dimension}"
            )
        incoming_ids = [chunk["chunk_id"] for chunk in chunks]
        if len(set(incoming_ids)) != len(incoming_ids):
            raise ValueError("An upsert batch cannot contain duplicate chunk ids")
        existing_count = len(self._vector_ids(incoming_ids))
        projected_count = self.count() + len(chunks) - existing_count
        if projected_count > self.max_flat_vectors:
            raise ValueError(
                "Flat FAISS index capacity exceeded; configure a trained IVF/PQ backend"
            )

        if self.dimension is None:
            self.dimension = int(matrix.shape[1])
            self._set_metadata("dimension", str(self.dimension))
        if self.index is None:
            self.index = self._new_index(self.dimension)

        vector_ids: List[int] = []
        existing_ids: List[int] = []
        try:
            with self.connection:
                for chunk, vector in zip(chunks, matrix):
                    chunk_id = chunk["chunk_id"]
                    existing = self.connection.execute(
                        "SELECT vector_id FROM chunks WHERE chunk_id = ?",
                        (chunk_id,),
                    ).fetchone()
                    if existing:
                        vector_id = int(existing["vector_id"])
                        existing_ids.append(vector_id)
                        self.connection.execute(
                            """
                            UPDATE chunks
                            SET content_hash=?, content=?, metadata_json=?,
                                embedding=?, dimension=?
                            WHERE chunk_id=?
                            """,
                            (
                                chunk["content_hash"],
                                chunk["content"],
                                json.dumps(chunk.get("metadata", {}), sort_keys=True),
                                vector.tobytes(),
                                self.dimension,
                                chunk_id,
                            ),
                        )
                    else:
                        cursor = self.connection.execute(
                            """
                            INSERT INTO chunks(
                                chunk_id, content_hash, content, metadata_json,
                                embedding, dimension
                            ) VALUES (?, ?, ?, ?, ?, ?)
                            """,
                            (
                                chunk_id,
                                chunk["content_hash"],
                                chunk["content"],
                                json.dumps(chunk.get("metadata", {}), sort_keys=True),
                                vector.tobytes(),
                                self.dimension,
                            ),
                        )
                        vector_id = int(cursor.lastrowid)
                    vector_ids.append(vector_id)

                # Keep the SQLite transaction open until the corresponding
                # FAISS mutation and atomic index-file replace both succeed.
                if existing_ids:
                    self.index.remove_ids(np.asarray(existing_ids, dtype="int64"))
                self.index.add_with_ids(
                    matrix,
                    np.asarray(vector_ids, dtype="int64"),
                )
                self.save()
        except Exception:
            self._rebuild_index()
            raise

    @_locked
    def delete(self, chunk_ids: Sequence[str]) -> int:
        self._ensure_open()
        if not chunk_ids:
            return 0
        vector_ids = self._vector_ids(chunk_ids)
        if not vector_ids:
            return 0

        try:
            with self.connection:
                for start in range(0, len(chunk_ids), 900):
                    batch = list(chunk_ids[start:start + 900])
                    placeholders = ",".join("?" for _ in batch)
                    self.connection.execute(
                        f"DELETE FROM chunks WHERE chunk_id IN ({placeholders})",
                        tuple(batch),
                    )
                if self.index is not None:
                    self.index.remove_ids(np.asarray(vector_ids, dtype="int64"))
                    self.save()
        except Exception:
            self._rebuild_index()
            raise
        return len(vector_ids)

    def _vector_ids(self, chunk_ids: Sequence[str]) -> List[int]:
        """Resolve ids in batches below SQLite's common parameter limit."""
        vector_ids: List[int] = []
        for start in range(0, len(chunk_ids), 900):
            batch = list(chunk_ids[start:start + 900])
            placeholders = ",".join("?" for _ in batch)
            rows = self.connection.execute(
                f"SELECT vector_id FROM chunks WHERE chunk_id IN ({placeholders})",
                tuple(batch),
            ).fetchall()
            vector_ids.extend(int(row["vector_id"]) for row in rows)
        return vector_ids

    @_locked
    def query(self, embedding: Any, k: int) -> List[Dict[str, Any]]:
        self._ensure_open()
        if self.index is None or self.count() == 0 or k <= 0:
            return []
        query = self._matrix(embedding)
        if query.shape[1] != self.dimension:
            raise ValueError("Query embedding dimension does not match vector store")
        scores, ids = self.index.search(query, min(k, self.count()))
        results = []
        for vector_id, score in zip(ids[0], scores[0]):
            if int(vector_id) < 0:
                continue
            row = self.connection.execute(
                "SELECT * FROM chunks WHERE vector_id = ?",
                (int(vector_id),),
            ).fetchone()
            if row:
                results.append(self._row_result(row, float(score)))
        return results

    def _row_result(
        self, row: sqlite3.Row, score: Optional[float] = None
    ) -> Dict[str, Any]:
        result = {
            "chunk_id": row["chunk_id"],
            "content_hash": row["content_hash"],
            "content": row["content"],
            "metadata": json.loads(row["metadata_json"]),
        }
        if score is not None:
            result["score"] = score
        return result

    @_locked
    def all_documents(self) -> List[Dict[str, Any]]:
        self._ensure_open()
        rows = self.connection.execute(
            "SELECT * FROM chunks ORDER BY vector_id"
        ).fetchall()
        return [
            {
                "content": row["content"],
                "metadata": json.loads(row["metadata_json"]),
            }
            for row in rows
        ]

    @_locked
    def save(self) -> None:
        self._ensure_open()
        if self.index is None:
            self._remove_index_file()
            return
        temp_path = self.index_path.with_suffix(".faiss.tmp")
        self.faiss.write_index(self.index, str(temp_path))
        os.replace(temp_path, self.index_path)

    @_locked
    def load(self) -> None:
        self._ensure_open()
        stored_count = self.count()
        if stored_count == 0 or self.dimension is None:
            self.index = None
            self._remove_index_file()
            return
        try:
            if self.index_path.exists():
                candidate = self.faiss.read_index(str(self.index_path))
                if candidate.ntotal == stored_count:
                    self.index = candidate
                    return
            self._rebuild_index()
        except Exception:
            logger.warning("Rebuilding inconsistent FAISS index", exc_info=True)
            self._rebuild_index()

    def _rebuild_index(self) -> None:
        rows = self.connection.execute(
            "SELECT vector_id, embedding, dimension FROM chunks ORDER BY vector_id"
        ).fetchall()
        if not rows:
            self.index = None
            self._remove_index_file()
            return
        dimension = int(rows[0]["dimension"])
        vectors = np.vstack(
            [
                np.frombuffer(row["embedding"], dtype="float32").reshape(1, dimension)
                for row in rows
            ]
        )
        self.index = self._new_index(dimension)
        self.index.add_with_ids(
            np.ascontiguousarray(vectors),
            np.asarray([int(row["vector_id"]) for row in rows], dtype="int64"),
        )
        self.dimension = dimension
        self.save()

    @_locked
    def count(self) -> int:
        self._ensure_open()
        return int(self.connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

    @_locked
    def clear(self, delete_files: bool = False) -> None:
        self._ensure_open()
        if delete_files:
            self.connection.close()
            self.connection = None
            self.index = None
            for path in (
                self.index_path,
                self.db_path,
                Path(f"{self.db_path}-wal"),
                Path(f"{self.db_path}-shm"),
            ):
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
            self.dimension = None
            return

        with self.connection:
            self.connection.execute("DELETE FROM chunks")
            self.connection.execute(
                "DELETE FROM store_metadata WHERE key = 'dimension'"
            )
        self.index = None
        self.dimension = None
        self._remove_index_file()

    def files_exist(self) -> bool:
        return self.db_path.exists() or self.index_path.exists()

    def _remove_index_file(self) -> None:
        try:
            self.index_path.unlink()
        except FileNotFoundError:
            pass

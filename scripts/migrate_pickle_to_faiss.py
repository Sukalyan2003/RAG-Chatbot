"""Migrate a trusted legacy embeddings pickle into the FAISS vector store.

Pickle can execute code while loading. Only run this against a cache created by
this application in an environment you trust.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
from pathlib import Path
from typing import Dict, Tuple

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from core.vector_store import FaissVectorStore  # noqa: E402


def _content_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]


def _document_key(doc: Dict) -> Tuple:
    metadata = doc.get("metadata", {})
    marker = (
        metadata.get("chunk_id"),
        metadata.get("item_id"),
        metadata.get("row_id"),
    )
    return (
        metadata.get("source", ""),
        metadata.get("file_name", ""),
        metadata.get("type", ""),
        marker,
        metadata.get("content_hash") or _content_hash(doc.get("content", "")),
    )


def migrate_pickle(
    cache_path: Path,
    store_path: Path,
    archive: bool = True,
) -> int:
    """Migrate one legacy cache and return the imported chunk count."""
    cache_path = Path(cache_path)
    store_path = Path(store_path)
    if not cache_path.is_file():
        raise FileNotFoundError(cache_path)

    backup_path = cache_path.with_suffix(".pkl.bak")
    if archive and backup_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing migration backup: {backup_path}"
        )

    with cache_path.open("rb") as cache_file:
        payload = pickle.load(cache_file)

    documents = payload.get("documents") or []
    embeddings = payload.get("embeddings") or []
    model_name = payload.get("model_name")
    if not model_name:
        raise ValueError("Legacy cache does not declare model_name")
    if len(documents) != len(embeddings):
        raise ValueError("Legacy document and embedding counts differ")
    if not documents:
        raise ValueError("Legacy cache is empty")

    store = FaissVectorStore(str(store_path), model_name=model_name)
    if store.count():
        raise ValueError("Target vector store is not empty")

    rows = []
    for document in documents:
        metadata = dict(document.get("metadata", {}))
        content = document.get("content", "")
        metadata.setdefault("content_hash", _content_hash(content))
        migrated = {"content": content, "metadata": metadata}
        rows.append(
            {
                "chunk_id": repr(_document_key(migrated)),
                "content_hash": metadata["content_hash"],
                "content": content,
                "metadata": metadata,
            }
        )

    store.upsert(rows, embeddings)
    imported = store.count()
    if imported != len(documents):
        raise RuntimeError(
            f"Migration count mismatch: expected {len(documents)}, stored {imported}"
        )
    if archive:
        os.replace(cache_path, backup_path)
    return imported


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Migrate a trusted legacy embeddings pickle to FAISS"
    )
    parser.add_argument(
        "--config",
        default=str(ROOT / "config" / "config.json"),
        help="Runtime config used to resolve the vector-store path",
    )
    parser.add_argument(
        "--cache",
        default=str(ROOT / "data" / "embeddings" / "embeddings_cache.pkl"),
        help="Trusted legacy pickle path",
    )
    parser.add_argument(
        "--keep-pickle",
        action="store_true",
        help="Do not archive the legacy pickle after verification",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as config_file:
        config = json.load(config_file)
    configured_path = config.get("vector_store", {}).get("path")
    if not configured_path or configured_path == "data/embeddings":
        configured_path = config["paths"]["embeddings_dir"]
    store_path = Path(configured_path)
    if not store_path.is_absolute():
        store_path = ROOT / store_path

    imported = migrate_pickle(
        Path(args.cache),
        store_path,
        archive=not args.keep_pickle,
    )
    print(f"Migrated {imported} chunks to {store_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


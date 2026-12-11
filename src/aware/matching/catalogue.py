"""Local catalogue and content-addressed document vectors."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import struct
from collections.abc import Mapping, Sequence
from contextlib import closing
from pathlib import Path
from typing import Any


def _digest(text: str) -> bytes:
    return hashlib.sha256(text.encode()).digest()


class SQLiteCatalogue:
    """One local file per trust boundary. Text and metadata are stored in plaintext."""

    def __init__(self, path: str | Path):
        if str(path) in ("", ":memory:"):
            raise ValueError("A persistent SQLite path is required")
        self.path = Path(path).absolute()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS aware_documents(
                    id TEXT PRIMARY KEY, body TEXT NOT NULL, metadata TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS aware_vectors(
                    space TEXT NOT NULL, digest BLOB NOT NULL, vector BLOB NOT NULL,
                    PRIMARY KEY(space,digest)
                );
            """)

    def upsert(
        self,
        documents: Mapping[str, str],
        *,
        metadata: Mapping[str, Mapping[str, object]] | None = None,
    ) -> None:
        """Insert or replace supplied records atomically. Omitted metadata becomes {}."""
        metadata = metadata or {}
        if metadata.keys() - documents.keys():
            raise ValueError("Metadata must refer to a supplied document")
        rows = []
        for key, text in documents.items():
            if (
                not isinstance(key, str)
                or not key.strip()
                or not isinstance(text, str)
                or not text.strip()
            ):
                raise ValueError("Expected nonempty document identifiers and text")
            rows.append((key, text, json.dumps(dict(metadata.get(key, {})), allow_nan=False)))
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executemany("INSERT OR REPLACE INTO aware_documents VALUES (?,?,?)", rows)

    def documents(self) -> dict[str, str]:
        with closing(sqlite3.connect(self.path)) as db:
            return dict(db.execute("SELECT id,body FROM aware_documents ORDER BY id"))

    def metadata(self, key: str) -> dict[str, Any]:
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT metadata FROM aware_documents WHERE id=?", (key,)).fetchone()
        if row is None:
            raise KeyError(key)
        result: dict[str, Any] = json.loads(row[0])
        return result

    def vectors(self, space: str, texts: Sequence[str]) -> dict[str, list[float]]:
        result = {}
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN")
            for text in dict.fromkeys(texts):
                row = db.execute(
                    "SELECT vector FROM aware_vectors WHERE space=? AND digest=?",
                    (space, _digest(text)),
                ).fetchone()
                if row is not None:
                    blob = row[0]
                    vector = list(struct.unpack(f"<{len(blob) // 8}d", blob))
                    if not math.isclose(math.hypot(*vector), 1.0):
                        raise ValueError("Invalid cached unit vector")
                    result[text] = vector
        return result

    def save_vectors(self, space: str, vectors: Mapping[str, Sequence[float]]) -> None:
        rows = []
        for text, vector in vectors.items():
            if not math.isclose(math.hypot(*vector), 1.0):
                raise ValueError("Expected unit vectors")
            rows.append((space, _digest(text), struct.pack(f"<{len(vector)}d", *vector)))
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executemany("INSERT OR REPLACE INTO aware_vectors VALUES (?,?,?)", rows)

    def clear_vectors(self) -> None:
        """Invalidate all cached models, leaving the document catalogue untouched."""
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DELETE FROM aware_vectors")

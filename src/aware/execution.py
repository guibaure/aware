"""Persist intent, raw reply and validated output at separate transaction boundaries."""

import hashlib
import json
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from uuid import uuid4


def encode(value: object) -> str:
    """Canonical JSON for persisted data."""
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def digest(value: object) -> str:
    """Identify a JSON value."""
    return hashlib.sha256(encode(value).encode()).hexdigest()


@dataclass(frozen=True)
class ExecutionManifest:
    """Capture configuration and component revisions."""

    definition: str
    settings: dict[str, Any]
    origins: dict[str, str]


@dataclass(frozen=True)
class OperationContext:
    """Identify a physical attempt."""

    run_id: str
    location: str
    attempt: str
    generation: int
    inputs: Any


@dataclass(frozen=True)
class OperationResult:
    """Keep the original reply and provider accounting."""

    raw: Any
    usage: dict[str, Any]


class Executor(Protocol):
    """Transport for registered components."""

    def __call__(self, op: OperationContext) -> OperationResult:
        """Execute one request."""
        ...


class Journal:
    """Single coordinator with optimistic ownership and write-ahead intents."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                if (
                    db.execute("pragma application_id").fetchone()[0] != 145612
                    or db.execute("pragma user_version").fetchone()[0] != 2
                ):
                    raise ValueError("Incompatible execution database")
        else:
            with closing(sqlite3.connect(path)) as db:
                db.executescript("""
                BEGIN IMMEDIATE;
                CREATE TABLE runs(id TEXT PRIMARY KEY,
                    manifest TEXT,generation INTEGER,revision INTEGER,calls INTEGER,state TEXT);
                CREATE TABLE operations(run TEXT,
                    location TEXT,input TEXT,attempt TEXT,raw TEXT,output TEXT,
                    PRIMARY KEY(run,location));
                CREATE TABLE attempts(id TEXT PRIMARY KEY,run TEXT,
                    location TEXT,raw TEXT,usage TEXT);
                CREATE TABLE links(parent TEXT,name TEXT,position INTEGER,child TEXT UNIQUE,
                    grant_calls INTEGER,result TEXT,PRIMARY KEY(parent,name,position));
                CREATE TABLE events(run TEXT,revision INTEGER,
                    location TEXT,
                    kind TEXT,PRIMARY KEY(run,revision));
                PRAGMA application_id=145612;
                PRAGMA user_version=2;
                COMMIT;""")

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Serialise only local mutations."""
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("begin immediate")
            yield db

    def open(self, key: str, manifest: ExecutionManifest) -> "Session":
        """Acquire a new generation for a run with an identical manifest."""
        frozen = encode(vars(manifest))
        with self.transaction() as db:
            db.execute("insert or ignore into runs values(?,?,0,0,0,NULL)", (key, frozen))
            row = db.execute(
                "update runs set generation=generation+1 where id=? and manifest=? "
                "returning generation,revision",
                (key, frozen),
            ).fetchone()
            if not row:
                raise ValueError("Run manifest changed")
            return Session(self, key, row[0], row[1], json.loads(frozen)["settings"])


@dataclass
class Session:
    """Execute a sequence of versioned operations with explicit loop occurrences."""

    journal: Journal
    key: str
    generation: int
    revision: int
    settings: dict[str, Any]

    retry_pending: bool = False

    @contextmanager
    def change(self, location: str, kind: str) -> Iterator[sqlite3.Connection]:
        """Fence stale writers and atomically append an event."""
        with self.journal.transaction() as db:
            if db.execute(
                "select 1 from events where run=? and kind='cancelled'", (self.key,)
            ).fetchone():
                raise RuntimeError("Run cancelled")
            if not db.execute(
                "update runs set revision=revision+1 where id=? and generation=? and revision=?",
                (self.key, self.generation, self.revision),
            ).rowcount:
                raise RuntimeError("Stale owner")
            yield db
            db.execute(
                "insert into events values(?,?,?,?)", (self.key, self.revision + 1, location, kind)
            )
        self.revision += 1

    def cancel(self) -> None:
        """Fence the entire subtree while preserving attempts and outstanding charges."""
        with self.change("control", "cancelled") as db:
            rows = db.execute(
                """
                with recursive tree(id) as (
                select child from links where parent=?
                union select child from links join tree on links.parent=tree.id)
                update runs set generation=generation+1,revision=revision+1
                where id in (select id from tree)
                and id not in (select child from links where result is not null)
                returning id,revision""",
                (self.key,),
            ).fetchall()
            db.executemany("insert into events values(?,?,'control','cancelled')", rows)

    def reconcile(
        self, location: str, attempt: str, response: OperationResult, evidence: str
    ) -> None:
        """Record a verified provider reply for the current unresolved attempt."""
        if not evidence.strip():
            raise ValueError("Missing reconciliation evidence")
        raw = encode(response.raw)
        with self.change(location, "reconciled:" + evidence) as db:
            if not db.execute(
                "update operations set raw=? where run=? and location=? "
                "and attempt=? and raw is null",
                (raw, self.key, location, attempt),
            ).rowcount:
                raise RuntimeError("Attempt is not pending")
            db.execute(
                "update attempts set raw=?,usage=? where id=?",
                (raw, encode(response.usage), attempt),
            )

    def perform(
        self,
        location: str,
        inputs: Any,
        execute: Executor,
        validate: Callable[[Any], Any],
        *,
        model: bool = False,
        retry: bool = False,
    ) -> Any:
        """Execute once or resume from a durable reply. Include occurrence in location."""
        pair = (self.key, location)
        payload = encode([inputs, model])
        with self.journal.transaction() as db:
            row = db.execute(
                "select input,attempt,raw,output from operations where run=? and location=?", pair
            ).fetchone()
        if row and row[0] != payload:
            raise ValueError("Operation input changed")
        if row and row[3] is not None:
            return json.loads(row[3])
        if row and row[2] is not None:
            attempt, raw = row[1], row[2]
        else:
            if (
                row
                and not (retry or self.retry_pending)
                and self.settings["uncertain_policy"] != "retry"
            ):
                raise RuntimeError("Uncertain operation, no durable reply")
            attempt = uuid4().hex
            with self.change(location, "intent") as db:
                if db.execute(
                    "select 1 from links where child=? and result is not null", (self.key,)
                ).fetchone():
                    raise RuntimeError("Closed child")
                if model and "model" not in self.settings.get("capabilities", ["model"]):
                    raise PermissionError
                n = db.execute(
                    "select count(*) from attempts where run=? and location=?", pair
                ).fetchone()[0]
                if n >= self.settings["max_attempts"]:
                    raise RuntimeError("Attempt limit")
                if (
                    not n
                    and db.execute(
                        "select count(*) from operations where run=?", (self.key,)
                    ).fetchone()[0]
                    >= self.settings["max_steps"]
                ):
                    raise RuntimeError("Step limit")
                if (
                    model
                    and not db.execute(
                        "update runs set calls=calls+1 where id=? and calls+"
                        "(select coalesce(sum(grant_calls),0) from links where parent=runs.id)<?",
                        (self.key, self.settings["max_model_calls"]),
                    ).rowcount
                ):
                    raise RuntimeError("Model call limit")
                db.execute(
                    "insert or replace into operations values(?,?,?,?,NULL,NULL)",
                    (*pair, payload, attempt),
                )
                db.execute("insert into attempts values(?,?,?,NULL,NULL)", (attempt, *pair))
            response = execute(
                OperationContext(*pair, attempt, self.generation, json.loads(payload)[0])
            )
            raw = encode(response.raw)
            with self.change(location, "reply") as db:
                db.execute(
                    "update attempts set raw=?,usage=? where id=?",
                    (raw, encode(response.usage), attempt),
                )
                db.execute("update operations set raw=? where attempt=?", (raw, attempt))
        try:
            output = encode(validate(json.loads(raw)))
        except Exception as exc:
            with self.change(location, "validation_failed:" + type(exc).__name__):
                pass
            raise
        with self.change(location, "completed") as db:
            db.execute("update operations set output=? where attempt=?", (output, attempt))
            db.execute("update runs set state=? where id=?", (output, self.key))
        return json.loads(output)

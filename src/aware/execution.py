"""Persist intent, raw reply and validated output at separate transaction boundaries."""

import hashlib
import json
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import local
from typing import Any, Protocol
from uuid import uuid4

from aware.config import validate_option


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


@dataclass(frozen=True)
class PendingOperation:
    """An accepted request whose result will arrive separately."""

    attempt: str


class OperationPendingError(RuntimeError):
    """The executor has deferred completion of this attempt."""


class Executor(Protocol):
    """Transport for registered components."""

    def __call__(self, op: OperationContext) -> OperationResult | PendingOperation:
        """Execute one request."""
        ...


class Journal:
    """Single coordinator with optimistic ownership and write-ahead intents."""

    def __init__(self, path: Path):
        self._local = local()
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                if (
                    db.execute("pragma application_id").fetchone()[0] != 145612
                    or db.execute("pragma user_version").fetchone()[0] != 3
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
                CREATE TABLE policy_changes(run TEXT,revision INTEGER,reason TEXT,
                    previous TEXT,current TEXT,PRIMARY KEY(run,revision));
                CREATE TABLE lineage(run TEXT PRIMARY KEY,predecessor TEXT);
                CREATE TABLE requests(role TEXT,id TEXT,fingerprint TEXT,response TEXT,
                    PRIMARY KEY(role,id));
                CREATE TABLE deliveries(attempt TEXT PRIMARY KEY,owner TEXT,
                    component TEXT,job TEXT,worker TEXT,heartbeat REAL,reply TEXT);
                CREATE TABLE controls(run TEXT PRIMARY KEY,input TEXT,status TEXT);
                CREATE TABLE artifacts(owner TEXT,sha TEXT,size INTEGER,PRIMARY KEY(owner,sha));
                CREATE TABLE matching_steps(run TEXT,path TEXT,identity TEXT,data TEXT,
                    PRIMARY KEY(run,path));
                CREATE TABLE checkpoints(run TEXT PRIMARY KEY,data TEXT);
                CREATE TABLE transitions(run TEXT,revision INTEGER,data TEXT,
                    PRIMARY KEY(run,revision));
                PRAGMA application_id=145612;
                PRAGMA user_version=3;
                COMMIT;""")

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Serialise only local mutations."""
        active = getattr(self._local, "connection", None)
        if active is not None:
            yield active
            return
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("begin immediate")
            self._local.connection = db
            try:
                yield db
            finally:
                del self._local.connection

    def receipt(self, attempt: str, reply: OperationResult) -> None:
        """Store immutable evidence without giving the sender ownership of a run."""
        with self.transaction() as db:
            record_receipt(db, attempt, reply)

    def resume(self, key: str, revision: int) -> "Session":
        """Claim a specific revision using the last authorised settings."""
        with self.transaction() as db:
            row = db.execute(
                "update runs set generation=generation+1, revision=revision+1 "
                "where id=? and revision=? "
                "returning generation,manifest",
                (key, revision),
            ).fetchone()
            if not row:
                raise RuntimeError("Stale revision")
            db.execute("insert into events values (?,?,'control','resumed')", (key, revision + 1))
            return Session(self, key, row[0], revision + 1, json.loads(row[1])["settings"])

    def open(self, key: str, manifest: ExecutionManifest) -> "Session":
        """Acquire a new generation for a run with an identical manifest."""
        if not key.strip() or not manifest.definition.strip():
            raise ValueError("A run and definition identity are required")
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


def record_receipt(db: sqlite3.Connection, attempt: str, reply: OperationResult) -> None:
    """Write an attempt receipt once, accepting only identical redelivery."""
    raw, usage = encode(reply.raw), encode(reply.usage)
    if not db.execute(
        "update attempts set raw=?,usage=? where id=? and (raw is null or (raw=? and usage=?))",
        (raw, usage, attempt, raw, usage),
    ).rowcount:
        raise ValueError("Unknown attempt or conflicting receipt")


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
            if db.execute(
                "select 1 from events where run=? and kind='terminal'", (self.key,)
            ).fetchone():
                raise RuntimeError("Terminal run")
            if db.execute(
                "select 1 from links where child=? and result is not null", (self.key,)
            ).fetchone():
                raise RuntimeError("Closed child")
            manifest = db.execute("select manifest from runs where id=?", (self.key,)).fetchone()[0]
            if json.loads(manifest)["settings"] != self.settings:
                raise RuntimeError("Session settings changed")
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

    def configure(self, changes: dict[str, Any], *, reason: str) -> None:
        """Audit a root policy change or a budget increase without changing prior events."""
        if not reason.strip() or not changes:
            raise ValueError("Missing policy change or justification")
        with self.change("control", "configured") as db:
            if db.execute("select 1 from links where child=?", (self.key,)).fetchone():
                raise PermissionError("Child grants are fixed")
            old = db.execute("select manifest from runs where id=?", (self.key,)).fetchone()[0]
            updated = json.loads(old)
            for key, raw in changes.items():
                if key not in {
                    "approval_policy",
                    "uncertain_policy",
                    "max_steps",
                    "max_attempts",
                    "max_model_calls",
                }:
                    raise ValueError("Unsupported change")
                value = validate_option(key, raw)
                if key.startswith("max_") and value < self.settings[key]:
                    raise ValueError("Cannot reduce a budget")
                updated["settings"][key] = value
                updated["origins"][key] = "control"
            db.execute(
                "insert into policy_changes values (?,?,?,?,?)",
                (self.key, self.revision + 1, reason, old, encode(updated)),
            )
            db.execute("update runs set manifest=? where id=?", (encode(updated), self.key))
        self.settings = updated["settings"]

    def complete(self, output: Any, *, location: str | None = None) -> None:
        """Seal a root after its operations and child runs have finished."""
        with self.change("control", "terminal") as db:
            if db.execute(
                "select 1 from operations where run=? and output is null union all "
                "select 1 from links where child=? or (parent=? and result is null)",
                (self.key, self.key, self.key),
            ).fetchone():
                raise RuntimeError("Expected a root with no pending work")
            if location is not None:
                db.execute(
                    "insert into operations values(?,?,?,NULL,?,?)",
                    (self.key, location, encode([output, False]), encode(output), encode(output)),
                )
            db.execute("update runs set state=? where id=?", (encode(output), self.key))

    def rerun(self, key: str) -> "Session":
        """Create a fresh run linked to this immutable terminal result."""
        with self.journal.transaction() as db:
            if (
                not key.strip()
                or not db.execute(
                    "insert into runs select ?,manifest,1,0,0,NULL from runs where id=? "
                    "and generation=? and revision=? and exists "
                    "(select 1 from events where run=runs.id and kind='terminal')",
                    (key, self.key, self.generation, self.revision),
                ).rowcount
            ):
                raise RuntimeError("Expected a terminal run")
            db.execute("insert into lineage values (?,?)", (key, self.key))
            settings = json.loads(
                db.execute("select manifest from runs where id=?", (key,)).fetchone()[0]
            )["settings"]
        return Session(self.journal, key, 1, 0, settings)

    def usage(self) -> dict[str, Any]:
        """Aggregate physical model attempts, excluding unspent grants."""
        with self.journal.transaction() as db:
            rows = db.execute(
                """with recursive tree(id) as (select ? union all
                select child from links join tree on parent=tree.id)
                select a.usage from attempts a join operations o using(run,location)
                where a.run in (select id from tree) and json_extract(o.input,'$[1]')=1""",
                (self.key,),
            ).fetchall()
        totals: dict[str, int | float] = {}
        unknown = 0
        for (encoded,) in rows:
            usage = json.loads(encoded) if encoded else {}
            if not usage:
                unknown += 1
            for key, amount in usage.items():
                if type(amount) in (float, int):
                    totals[key] = totals.get(key, 0) + amount
        return {"calls": len(rows), "unknown_usage": unknown, "usage": totals}

    def accept_receipt(self, location: str, attempt: str) -> None:
        """Reconcile a verified receipt already held by the coordinator."""
        with self.journal.transaction() as db:
            row = db.execute(
                "select raw,usage from attempts where id=? and run=? and location=?",
                (attempt, self.key, location),
            ).fetchone()
        if not row or row[0] is None:
            raise ValueError("No verifiable receipt")
        self.reconcile(
            location,
            attempt,
            OperationResult(json.loads(row[0]), json.loads(row[1])),
            "receipt:" + attempt,
        )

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
            record_receipt(db, attempt, response)

    def perform(
        self,
        location: str,
        inputs: Any,
        execute: Executor,
        validate: Callable[[Any], Any],
        *,
        model: bool = False,
        retry: bool = False,
        commit: Callable[[sqlite3.Connection, Any], None] | None = None,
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
        if row and row[2] is None:
            with self.journal.transaction() as db:
                saved = db.execute("select raw from attempts where id=?", (row[1],)).fetchone()
            if saved and saved[0] is not None:
                self.accept_receipt(location, row[1])
                row = (row[0], row[1], saved[0], None)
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
            if isinstance(response, PendingOperation):
                if response.attempt != attempt:
                    raise ValueError("Mismatched pending attempt")
                raise OperationPendingError(attempt)
            self.journal.receipt(attempt, response)
            raw = encode(response.raw)
            with self.change(location, "reply") as db:
                if not db.execute(
                    "update operations set raw=? where attempt=? and raw is null", (raw, attempt)
                ).rowcount:
                    raise RuntimeError("Stale attempt")
        try:
            output = encode(validate(json.loads(raw)))
        except Exception as exc:
            with self.change(location, "validation_failed:" + type(exc).__name__):
                pass
            raise
        with self.change(location, "completed") as db:
            db.execute("update operations set output=? where attempt=?", (output, attempt))
            db.execute("update runs set state=? where id=?", (output, self.key))
            if commit is not None:
                commit(db, json.loads(output))
        return json.loads(output)

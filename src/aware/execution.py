"""Persist intent, raw reply and validated output at separate transaction boundaries."""

import hashlib
import json
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from threading import local
from typing import Any, Protocol, cast
from uuid import uuid4

from aware.config import validate_option
from aware.objectives import (
    Acceptance,
    DecisionContext,
    ObjectiveSpec,
    Observation,
    Rules,
    assess,
)

# Settings that `Session.configure` can change. Children inherit all but the call budget.
INHERITED = ("approval_policy", "uncertain_policy", "max_steps", "max_attempts")
CHANGEABLE = (*INHERITED, "max_model_calls")


def encode(value: object) -> str:
    """Canonical JSON for persisted data."""
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def digest(value: object) -> str:
    """Identify a JSON value."""
    return hashlib.sha256(encode(value).encode()).hexdigest()


@dataclass(frozen=True)
class ExecutionManifest:
    """Capture the objective, the configuration and the component revisions."""

    definition: str
    settings: dict[str, Any]
    origins: dict[str, str]
    objective: ObjectiveSpec

    @classmethod
    def decode(cls, saved: str) -> "ExecutionManifest":
        """Read the manifest of a saved run."""
        fields = json.loads(saved)
        return cls(**{**fields, "objective": ObjectiveSpec(**fields["objective"])})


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


class UncertainOperationError(RuntimeError):
    """A call was sent, and nobody knows its outcome. Reconcile it, or authorise another."""


class StaleDecisionError(RuntimeError):
    """The context no longer allows the work that a decision reserved. Decide again."""


class _OperationChangedError(RuntimeError):
    """Another caller advanced the operation just before a new attempt."""


class Executor(Protocol):
    """Transport for registered components."""

    def __call__(self, op: OperationContext) -> OperationResult | PendingOperation:
        """Execute one request."""
        ...


class Journal:
    """Single coordinator with optimistic ownership and write-ahead intents.

    Args:
        path: The database. It is created if it doesn't exist.
        rules: What the objectives of its runs name. A run whose objective needs another rule
            can't start.

    Raises:
        ValueError: If the file isn't a journal of this version.
    """

    def __init__(self, path: Path, rules: Rules | None = None):
        self._local = local()
        self.path = path
        self.rules = dict(rules or {})
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                if (
                    db.execute("pragma application_id").fetchone()[0] != 145612
                    or db.execute("pragma user_version").fetchone()[0] != 4
                ):
                    raise ValueError("Incompatible execution database")
        else:
            with closing(sqlite3.connect(path)) as db:
                db.executescript("""
                BEGIN IMMEDIATE;
                CREATE TABLE runs(id TEXT PRIMARY KEY,
                    manifest TEXT,generation INTEGER,revision INTEGER,calls INTEGER,state TEXT,
                    acceptance TEXT);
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
                CREATE TABLE lineage(run TEXT PRIMARY KEY,predecessor TEXT,reason TEXT);
                CREATE TABLE observations(run TEXT,id TEXT,data TEXT,PRIMARY KEY(run,id));
                CREATE TABLE decisions(run TEXT,location TEXT,occurrence INTEGER,data TEXT,
                    PRIMARY KEY(run,location,occurrence));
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
                PRAGMA user_version=4;
                COMMIT;""")

    @property
    def active(self) -> bool:
        """Whether this thread has a transaction open."""
        return getattr(self._local, "connection", None) is not None

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Serialise only local mutations. A nested transaction that fails is undone alone.

        If the outer one fails, open again the sessions that were opened or changed inside it.
        """
        active = getattr(self._local, "connection", None)
        if active is not None:
            active.execute("savepoint nested")
            try:
                yield active
            except BaseException:
                active.execute("rollback to nested")
                raise
            finally:
                active.execute("release nested")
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
        """Acquire a new generation for a run with an identical manifest.

        After `Session.configure`, the original manifest still opens the run. The session then
        uses the audited settings.

        Raises:
            ValueError: If the manifest has changed, or if its objective needs an unknown rule.
        """
        if not key.strip() or not manifest.definition.strip():
            raise ValueError("A run and definition identity are required")
        manifest.objective.require(self.rules)
        frozen = encode(asdict(manifest))
        with self.transaction() as db:
            db.execute("insert or ignore into runs values(?,?,0,0,0,NULL,NULL)", (key, frozen))
            (current,) = db.execute("select manifest from runs where id=?", (key,)).fetchone()
            original = db.execute(
                "select previous from policy_changes where run=? order by revision limit 1", (key,)
            ).fetchone()
            if frozen != current and (original is None or frozen != original[0]):
                raise ValueError("Run manifest changed")
            row = db.execute(
                "update runs set generation=generation+1 where id=? returning generation,revision",
                (key,),
            ).fetchone()
            return Session(self, key, row[0], row[1], json.loads(current)["settings"])

    def fork(
        self,
        predecessor: str,
        key: str,
        manifest: ExecutionManifest,
        *,
        reason: str,
        revision: int | None = None,
    ) -> "Session":
        """Start a run that replaces another one, or open it again.

        Use it when the objective, a prompt or a policy changes. The replaced run is cancelled
        if it could still progress. It keeps its manifest, its observations and its decisions,
        and none of its operations starts again. Linked runs share one budget: the calls of each
        count against the limit of the others. For an independent repetition with its own
        budget, use `Session.rerun`.

        Args:
            predecessor: The run to replace. It can't be a child.
            key: Identifier of the new run.
            manifest: What changes, and what stays the same.
            reason: Why the run was replaced.
            revision: The revision of the predecessor that the caller has read. By default, any.

        Raises:
            RuntimeError: If `key` is already another run, or if the predecessor has progressed
                since the given revision.
            ValueError: If the reason is missing, if the predecessor is a child or doesn't
                exist, or if the saved link or manifest differs.
        """
        if not reason.strip():
            raise ValueError("Missing reason")
        with self.transaction() as db:
            link = db.execute(
                "select predecessor,reason from lineage where run=?", (key,)
            ).fetchone()
            if link is None:
                if db.execute("select 1 from runs where id=?", (key,)).fetchone():
                    raise RuntimeError("Run already exists")
                row = db.execute(
                    "select revision from runs where id=? and id not in (select child from links)",
                    (predecessor,),
                ).fetchone()
                if not row:
                    raise ValueError("Expected a run other than a child")
                if revision is not None and revision != row[0]:
                    raise RuntimeError("Stale revision")
                if not db.execute(
                    "select 1 from events where run=? and kind in ('terminal','cancelled')",
                    (predecessor,),
                ).fetchone():
                    self.resume(predecessor, row[0]).cancel()
                db.execute("insert into lineage values (?,?,?)", (key, predecessor, reason))
            elif link != (predecessor, reason):
                raise ValueError("Run lineage changed")
            return self.open(key, manifest)


def budget(db: sqlite3.Connection, key: str) -> tuple[int, int]:
    """Count the calls sent, and those reserved, by a run and the runs linked to it.

    A closed child counts for the calls that it made, and an open one for its whole grant.
    """
    row = db.execute(
        """with recursive ancestry(id) as (
          select ? union
          select predecessor from lineage join ancestry on run=id where reason is not null),
        linked(id) as (
          select id from ancestry union
          select run from lineage join linked on predecessor=id where reason is not null)
        select
          (select coalesce(sum(calls),0) from runs where id in (select id from linked))
          + (select coalesce(sum(grant_calls),0) from links
             where parent in (select id from linked) and result is not null),
          (select coalesce(sum(grant_calls),0) from links
             where parent in (select id from linked) and result is null)
          + (select count(*) from operations
             where run in (select id from linked) and attempt is null
             and json_extract(input,'$[1]')=1
             and not exists (select 1 from links where child=run and result is not null)
             and not exists (select 1 from events
               where run=operations.run and kind in ('cancelled','terminal')))
        """,
        (key,),
    ).fetchone()
    return row[0], row[1]


def own_observations(db: sqlite3.Connection, key: str) -> list[str]:
    """Identify what a run observed itself, which is what its parent can read."""
    rows = db.execute("select id from observations where run=? order by rowid", (key,))
    return [row[0] for row in rows]


def require_same_inputs(
    db: sqlite3.Connection, run: str, predecessor: str, depends: tuple[str, ...] | None
) -> None:
    """Check that content of a replaced run is still valid for the run that replaces it.

    Raises:
        PermissionError: If `run` doesn't replace `predecessor`.
        ValueError: If a dependency has changed, or if the manifests or the inputs of a client
            differ and nobody states what the content depends on.
    """
    if not db.execute(
        "select 1 from lineage where run=? and predecessor=?", (run, predecessor)
    ).fetchone():
        raise PermissionError("The content doesn't belong to the replaced run")
    old, new = (
        db.execute(
            "select manifest,input from runs left join controls on run=id where id=?", (key,)
        ).fetchone()
        for key in (predecessor, run)
    )
    if depends is None:
        if old == new:
            return
        raise ValueError("The runs differ: state the dependencies, or produce it again")
    old, new = (
        {**json.loads(manifest), **json.loads(manifest)["settings"], "input": given}
        for manifest, given in (old, new)
    )
    changed = [
        name for name in depends if name not in old or name not in new or old[name] != new[name]
    ]
    if changed:
        raise ValueError(f"Changed dependencies: {', '.join(changed)}")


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
    _objective: ObjectiveSpec | None = field(default=None, init=False, repr=False)

    # On Python 3.11, `cached_property` holds one lock for every session while it reads. A thread
    # that needs it inside a transaction would block the thread that holds it.
    @property
    def objective(self) -> ObjectiveSpec:
        """What the current step must achieve. A run starts with the objective of its manifest."""
        if self._objective is None:
            with self.journal.transaction() as db:
                (saved,) = db.execute(
                    "select manifest from runs where id=?", (self.key,)
                ).fetchone()
            self._objective = ExecutionManifest.decode(saved).objective
        return self._objective

    @objective.setter
    def objective(self, value: ObjectiveSpec) -> None:
        self._objective = value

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
        """Audit a root policy change or a budget increase without changing prior events.

        Unfinished descendants inherit the change, except for their call budget, which is the
        grant that their parent reserved.
        """
        if not reason.strip() or not changes:
            raise ValueError("Missing policy change or justification")
        with self.change("control", "configured") as db:
            if db.execute("select 1 from links where child=?", (self.key,)).fetchone():
                raise PermissionError("Child grants are fixed")
            values = {}
            for key, raw in changes.items():
                if key not in CHANGEABLE:
                    raise ValueError("Unsupported change")
                values[key] = validate_option(key, raw)
                if key.startswith("max_") and values[key] < self.settings[key]:
                    raise ValueError("Cannot reduce a budget")
            settings = self._apply(db, self.key, self.revision + 1, values, reason)
            inherited = {key: value for key, value in values.items() if key in INHERITED}
            children = db.execute(
                """with recursive tree(id) as (
                select child from links where parent=? and result is null
                union select child from links join tree on links.parent=tree.id
                where result is null)
                select id,revision+1 from runs where id in (select id from tree)""",
                (self.key,),
            ).fetchall()
            for child, revision in children if inherited else ():
                self._apply(db, child, revision, inherited, reason)
                db.execute("update runs set revision=? where id=?", (revision, child))
                db.execute(
                    "insert into events values(?,?,'control','configured')", (child, revision)
                )
        self.settings = settings

    @staticmethod
    def _apply(
        db: sqlite3.Connection, key: str, revision: int, values: dict[str, Any], reason: str
    ) -> dict[str, Any]:
        """Replace the settings of one run and keep its previous manifest."""
        (old,) = db.execute("select manifest from runs where id=?", (key,)).fetchone()
        manifest = json.loads(old)
        manifest["settings"].update(values)
        manifest["origins"].update(dict.fromkeys(values, "control"))
        updated = encode(manifest)
        db.execute(
            "insert into policy_changes values (?,?,?,?,?)", (key, revision, reason, old, updated)
        )
        db.execute("update runs set manifest=? where id=?", (updated, key))
        return dict(manifest["settings"])

    def complete(self, output: Any, *, location: str | None = None) -> Acceptance:
        """Seal a root after its operations and child runs have finished.

        Returns:
            Whether the output achieves the objective. An unmet criterion doesn't prevent the
            completion.
        """
        with self.change("control", "terminal") as db:
            if (
                self.pending(db)
                or db.execute(
                    "select 1 from links where child=? or (parent=? and result is null)",
                    (self.key, self.key),
                ).fetchone()
            ):
                raise RuntimeError("Expected a root with no pending work")
            if location is not None:
                db.execute(
                    "insert into operations values(?,?,?,NULL,?,?)",
                    (self.key, location, encode([output, False]), encode(output), encode(output)),
                )
            acceptance = self.assess(output)
            db.execute(
                "update runs set state=?,acceptance=? where id=?",
                (encode(output), encode(asdict(acceptance)), self.key),
            )
        return acceptance

    def pending(self, db: sqlite3.Connection) -> bool:
        """Whether an operation lacks its output.

        A decided operation that wasn't sent before the deadline is abandoned.
        """
        return bool(
            db.execute(
                "select 1 from operations where run=? and output is null "
                "and (attempt is not null or not ?)",
                (self.key, self.late()),
            ).fetchone()
        )

    def late(self) -> bool:
        """Whether the deadline of the run has passed."""
        deadline = self.settings.get("deadline")
        return deadline is not None and time.time() >= deadline

    def assess(self, output: Any) -> Acceptance:
        """Judge an output against the objective and the observations, without running anything.

        Raises:
            ValueError: If the journal lacks a rule of the objective.
        """
        self.objective.require(self.journal.rules)
        return assess(
            self.objective, json.loads(encode(output)), self.observations(), self.journal.rules
        )

    def record(self, location: str, output: Any) -> None:
        """Save what the application already holds, such as an answer, as a completed operation.

        Raises:
            RuntimeError: If the run has reached its step limit.
            ValueError: If this location holds something else, or if the journal lacks a rule of
                the objective.
        """
        # An object can't be mistaken for the input of `perform`, which is a list.
        given, saved, attempt = encode({"recorded": output}), encode(output), uuid4().hex
        self.objective.require(self.journal.rules)
        with self.journal.transaction() as db:
            row = db.execute(
                "select input from operations where run=? and location=?", (self.key, location)
            ).fetchone()
            if row:
                if row[0] != given:
                    raise ValueError("Operation input changed")
                return
            with self.change(location, "recorded"):
                (steps,) = db.execute(
                    "select count(*) from operations where run=?", (self.key,)
                ).fetchone()
                if steps >= self.settings["max_steps"]:
                    raise RuntimeError("Step limit")
                db.execute(
                    "insert into attempts values(?,?,?,?,?)",
                    (attempt, self.key, location, saved, encode({})),
                )
                db.execute(
                    "insert into operations values(?,?,?,?,?,?)",
                    (self.key, location, given, attempt, saved, saved),
                )

    def observe(
        self,
        kind: str,
        subject: str,
        artifact: Any,
        *,
        source: str,
        assessment: str | None = None,
        limits: tuple[str, ...] = (),
    ) -> Observation:
        """Save a qualified result once. `Observation` describes the arguments.

        To qualify an observation, observe again with its identity as the subject.

        Raises:
            ValueError: If the source is neither a completed operation nor a closed child.
        """
        if not kind.strip() or not subject.strip():
            raise ValueError("An observation requires a kind and a subject")
        saved = json.loads(encode([kind, subject, artifact, self.key, source, assessment, limits]))
        observation = Observation(digest(saved), *saved)
        with self.journal.transaction() as db:
            if db.execute(
                "select 1 from observations where run=? and id=?", (self.key, observation.identity)
            ).fetchone():
                return observation
        with self.change(source, "observed:" + kind) as db:
            if not db.execute(
                "select 1 from operations where run=? and location=? and output is not null "
                "union all select 1 from links where parent=? and child=? and result is not null",
                (self.key, source, self.key, source),
            ).fetchone():
                raise ValueError("Unknown source")
            self._keep(db, observation)
        return observation

    def _keep(self, db: sqlite3.Connection, observation: Observation) -> None:
        db.execute(
            "insert into observations values(?,?,?)",
            (self.key, observation.identity, encode(asdict(observation))),
        )

    def observations(self) -> tuple[Observation, ...]:
        """Return the observations of this run, then those of its closed direct children."""
        with self.journal.transaction() as db:
            rows = db.execute(
                "select data from observations where run=? or run in "
                "(select child from links where parent=? and result is not null) order by "
                "coalesce((select rowid from links where child=run and parent=?),0),rowid",
                (self.key, self.key, self.key),
            ).fetchall()
        return tuple(Observation(**json.loads(row[0])) for row in rows)

    def replaces(self) -> tuple[str, str] | None:
        """Return the run that this one replaces, and why, or None."""
        with self.journal.transaction() as db:
            row = db.execute(
                "select predecessor,reason from lineage where run=? and reason is not null",
                (self.key,),
            ).fetchone()
        return cast("tuple[str, str] | None", row)

    def previous_observations(self) -> tuple[Observation, ...]:
        """Return those of the run that this one replaces. Call `adopt` to rely on one."""
        with self.journal.transaction() as db:
            rows = db.execute(
                "select data from observations join lineage on observations.run=predecessor "
                "where lineage.run=? and reason is not null order by observations.rowid",
                (self.key,),
            ).fetchall()
        return tuple(Observation(**json.loads(row[0])) for row in rows)

    def adopt(self, identity: str, depends: tuple[str, ...] | None = None) -> Observation:
        """Reuse an observation of the run that this one replaces. It keeps its provenance.

        Args:
            identity: Which observation.
            depends: What it depends on: "definition", "objective", "input" for the input of a
                client, or names of settings. They must not have changed. Omit it only if
                nothing has.

        Raises:
            PermissionError: If the replaced run didn't have this observation, or if this run is
                an independent repetition.
            ValueError: If a dependency has changed or is unknown.
        """
        with self.journal.transaction() as db:
            row = db.execute(
                "select data,predecessor from observations join lineage "
                "on observations.run=predecessor "
                "where lineage.run=? and id=? and reason is not null",
                (self.key, identity),
            ).fetchone()
            if not row:
                raise PermissionError("The observation doesn't belong to the replaced run")
            require_same_inputs(db, self.key, row[1], depends)
            observation = Observation(**json.loads(row[0]))
            if db.execute(
                "select 1 from observations where run=? and id=?", (self.key, identity)
            ).fetchone():
                return observation
        with self.change("observations", "adopted:" + identity) as db:
            self._keep(db, observation)
        return observation

    def context(self) -> DecisionContext:
        """Gather what this run knows and may still spend."""
        with self.journal.transaction() as db:
            (manifest,) = db.execute("select manifest from runs where id=?", (self.key,)).fetchone()
            used, reserved = budget(db, self.key)
            uncertain = db.execute(
                """with recursive tree(id) as (
                  select ? union select child from links join tree on parent=tree.id
                  union select predecessor from lineage join tree on run=tree.id
                  where reason is not null)
                select o.run,o.location,o.attempt from operations o join attempts a on a.id=attempt
                where o.run in (select id from tree)
                and o.output is null and o.raw is null and a.raw is null
                order by o.run,o.location""",
                (self.key,),
            ).fetchall()
            return DecisionContext(
                self.key,
                self.objective,
                self.observations(),
                digest(json.loads(manifest)),
                tuple(self.settings.get("capabilities", ("model", "local"))),
                self.settings["max_model_calls"],
                used,
                reserved,
                tuple(uncertain),
                self.settings.get("deadline"),
                time.time(),
            )

    def rerun(self, key: str) -> "Session":
        """Create an independent repetition of this completed run, with its own budget."""
        with self.journal.transaction() as db:
            if (
                not key.strip()
                or not db.execute(
                    "insert into runs select ?,manifest,1,0,0,NULL,NULL from runs where id=? "
                    "and generation=? and revision=? and exists "
                    "(select 1 from events where run=runs.id and kind='terminal')",
                    (key, self.key, self.generation, self.revision),
                ).rowcount
            ):
                raise RuntimeError("Expected a terminal run")
            db.execute("insert into lineage values (?,?,NULL)", (key, self.key))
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
        """Fence the entire subtree and keep every attempt, including the uncertain ones.

        A parent that joins a cancelled child receives a "cancelled" result, and recovers the
        calls that the child never sent.
        """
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
            db.executemany(
                "update links set result=?,grant_calls="
                "(with recursive tree(id) as (select links.child union all "
                "select l.child from links l join tree on l.parent=tree.id) "
                "select sum(calls) from runs where id in (select id from tree)) "
                "where child=? and result is null",
                [
                    (
                        encode(
                            {
                                "run_id": key,
                                "status": "cancelled",
                                "output": None,
                                "observations": own_observations(db, key),
                            }
                        ),
                        key,
                    )
                    for key in (self.key, *(row[0] for row in rows))
                ],
            )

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
        """Execute once or resume from a durable reply. Include occurrence in location.

        Args:
            location: Stable name of this operation, including its occurrence in a loop.
            inputs: JSON inputs. They must not change when the run resumes.
            execute: Transport that runs the component.
            validate: Interprets the raw reply. The reply is saved first.
            model: Whether the call counts against the model budget.
            retry: Authorises another bounded attempt when the outcome is unknown, or when the
                saved reply fails validation. A provider may bill both calls.
            commit: Extra writes to save in the same transaction as the output.

        Raises:
            OperationPendingError: If the executor deferred the reply and it hasn't arrived.
            StaleDecisionError: If a constraint of the objective now refuses a decided operation,
                or if its decision was withdrawn.
            RuntimeError: If the outcome is unknown, a budget is used, or the session is stale.
        """
        payload = encode([inputs, model])
        retry = retry or self.retry_pending
        with self.journal.transaction() as db:
            row = db.execute(
                "select input,attempt,raw,output from operations where run=? and location=?",
                (self.key, location),
            ).fetchone()
        if row and row[0] != payload:
            raise ValueError("Operation input changed")
        if row and row[3] is not None:
            return json.loads(row[3])
        raw = None
        if row and row[1] is None:
            row = None  # A decision reserved this operation, and nothing was sent.
        if row:
            raw = row[2] if row[2] is not None else self._late_reply(location, row[1], retry)
            if raw is not None:
                try:
                    output = self._interpret(location, raw, validate)
                except Exception:
                    # Only an explicit retry replaces a saved reply that fails validation.
                    if not retry:
                        raise
                else:
                    return self._publish(location, row[1], output, commit)
        try:
            seen = (row[1], raw) if row else None
            attempt, raw = self._attempt(location, payload, execute, model, seen)
        except _OperationChangedError:
            return self.perform(
                location, inputs, execute, validate, model=model, retry=retry, commit=commit
            )
        return self._publish(location, attempt, self._interpret(location, raw, validate), commit)

    def _late_reply(self, location: str, attempt: str, retry: bool) -> str | None:
        """Adopt a receipt that arrived after its owner stopped. None allows a new attempt."""
        with self.journal.transaction() as db:
            (raw,) = db.execute("select raw from attempts where id=?", (attempt,)).fetchone()
            deferred = db.execute(
                "select 1 from events where run=? and kind=?", (self.key, "deferred:" + attempt)
            ).fetchone()
        if raw is not None:
            self.accept_receipt(location, attempt)
        elif deferred and not retry:
            raise OperationPendingError(attempt)
        elif not retry and self.settings["uncertain_policy"] != "retry":
            raise UncertainOperationError("Uncertain operation, no durable reply")
        return cast("str | None", raw)

    def _attempt(
        self,
        location: str,
        payload: str,
        execute: Executor,
        model: bool,
        seen: tuple[str, str | None] | None,
    ) -> tuple[str, str]:
        """Record the intent, call the executor outside any transaction, then save its reply.

        `seen` is the attempt to replace and its unusable reply, as the caller read them.
        """
        if self.journal.active:
            raise RuntimeError("A call can't be sent inside a transaction")
        pair = (self.key, location)
        attempt = uuid4().hex
        with self.change(location, "intent") as db:
            self.objective.require(self.journal.rules)
            if model and self.late():
                raise RuntimeError("Deadline passed")
            needed = "model" if model else "local"
            if needed not in self.settings.get("capabilities", [needed]):
                raise PermissionError(f"Missing capability: {needed}")
            # A receipt or another caller may have settled the operation in the meantime.
            current = db.execute(
                "select o.attempt,coalesce(o.raw,a.raw),o.output from operations o "
                "join attempts a on a.id=o.attempt where o.run=? and o.location=?",
                pair,
            ).fetchone()
            if current != (seen and (*seen, None)):
                raise _OperationChangedError
            n = db.execute(
                "select count(*) from attempts where run=? and location=?", pair
            ).fetchone()[0]
            if n >= self.settings["max_attempts"]:
                raise RuntimeError("Attempt limit")
            if (
                not n
                and db.execute(
                    "select count(*) from operations where run=? and location<>?", pair
                ).fetchone()[0]
                >= self.settings["max_steps"]
            ):
                raise RuntimeError("Step limit")
            # A call replaces the reservation that a decision made for it.
            reserved = db.execute(
                "select input from operations where run=? and location=? and attempt is null", pair
            ).fetchone()
            if reserved:
                if reserved[0] != payload:
                    raise ValueError("Operation input changed")
                from aware.decisions import recheck

                recheck(self, location)
            elif (
                not n
                and db.execute(
                    "select 1 from decisions where run=? and exists "
                    "(select 1 from json_each(data,'$.reserved') where value=?)",
                    pair,
                ).fetchone()
            ):
                raise StaleDecisionError(f"{location}: its decision was withdrawn")
            if model:
                limit = self.settings["max_model_calls"]
                if not reserved and sum(budget(db, self.key)) >= limit:
                    raise RuntimeError("Model call limit")
                db.execute("update runs set calls=calls+1 where id=?", (self.key,))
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
            with self.change(location, "deferred:" + attempt):
                pass
            raise OperationPendingError(attempt)
        self.journal.receipt(attempt, response)
        raw = encode(response.raw)
        with self.change(location, "reply") as db:
            if not db.execute(
                "update operations set raw=? where attempt=? and raw is null", (raw, attempt)
            ).rowcount:
                raise RuntimeError("Stale attempt")
        return attempt, raw

    def _interpret(self, location: str, raw: str, validate: Callable[[Any], Any]) -> str:
        """Validate a saved reply, or record why it is unusable."""
        try:
            return encode(validate(json.loads(raw)))
        except Exception as exc:
            with self.change(location, "validation_failed:" + type(exc).__name__):
                pass
            raise

    def _publish(
        self,
        location: str,
        attempt: str,
        output: str,
        commit: Callable[[sqlite3.Connection, Any], None] | None,
    ) -> Any:
        """Save the validated output with its state transition."""
        with self.change(location, "completed") as db:
            if not db.execute(
                "update operations set output=? "
                "where run=? and location=? and attempt=? and output is null",
                (output, self.key, location, attempt),
            ).rowcount:
                raise RuntimeError("Stale attempt")
            db.execute("update runs set state=? where id=?", (output, self.key))
            if commit is not None:
                commit(db, json.loads(output))
        return json.loads(output)

"""Authenticated, replayable commands for preinstalled workflows."""

import argparse
import base64
import json
import sqlite3
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

from aware.artifacts import ArtifactRef, Artifacts
from aware.config import DEFAULTS, resolve
from aware.execution import (
    CHANGEABLE,
    ExecutionManifest,
    Executor,
    Journal,
    OperationResult,
    Session,
    digest,
    encode,
)
from aware.objectives import ObjectiveSpec, unassessed

Payload = dict[str, Any]


class Components(Executor, Protocol):
    """Runs the default component, or another one that workers have registered."""

    def using(self, component: str) -> Executor:
        """Return the executor of a named, versioned component."""
        ...


@dataclass(frozen=True)
class Workflow:
    """Application code that clients can start by name.

    Attributes:
        objective: What it must achieve. The journal of the coordinator provides the rules.
        run: Receives the session, the input of the client and the components. It returns the
            output.
    """

    objective: ObjectiveSpec
    run: Callable[[Session, Any, Components], Any]


def field(body: Payload, key: str) -> str:
    """Accept non-empty identifiers only."""
    value = body[key]
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Invalid identifier")
    return value


def mutate(
    db: sqlite3.Connection, role: str, path: str, body: Payload, apply: Callable[[], Payload]
) -> Payload:
    """Record the acknowledgement in the same transaction as the command."""
    request = field(body, "request_id")
    fingerprint = digest([path, body])
    row = db.execute(
        "select fingerprint,response from requests where role=? and id=?", (role, request)
    ).fetchone()
    if row:
        if row[0] != fingerprint:
            raise RuntimeError("Request ID reused")
        return dict(json.loads(row[1]))
    response = apply()
    db.execute(
        "insert into requests values (?,?,?,?)", (role, request, fingerprint, encode(response))
    )
    return response


class Control:
    """Manage workflow ownership and durable commands on the coordinator."""

    def __init__(self, journal: Journal, workflows: Mapping[str, Workflow], timeout: int):
        self.journal = journal
        self.workflows = dict(workflows)
        for workflow in self.workflows.values():
            workflow.objective.require(journal.rules)
        self.timeout = timeout
        self.artifacts = Artifacts(journal.path.parent / "artifacts")

    def status(self, db: sqlite3.Connection, key: str) -> Payload:
        """Report heartbeat expiry as suspicion only, and why a paused run stopped."""
        row = db.execute(
            "select status,revision,state,acceptance,manifest "
            "from controls join runs on id=run where run=?",
            (key,),
        ).fetchone()
        if not row:
            raise KeyError(key)
        pending = db.execute(
            """with recursive tree(id) as (select ? union all
          select child from links join tree on tree.id=parent where result is null)
          select o.run,o.location,o.attempt,d.heartbeat from operations o
          left join deliveries d on d.attempt=o.attempt
          where o.run in (select id from tree) and o.output is null""",
            (key,),
        ).fetchall()
        objective = ExecutionManifest.decode(row[4]).objective
        reason = db.execute(
            "select kind from events where run=? and kind like 'paused:%' "
            "order by revision desc limit 1",
            (key,),
        ).fetchone()
        return {
            "run": key,
            "status": row[0],
            "reason": reason[0].removeprefix("paused:") if row[0] == "paused" else None,
            "revision": row[1],
            "output": json.loads(row[2]) if row[0] == "completed" else None,
            "acceptance": json.loads(row[3]) if row[3] else asdict(unassessed(objective)),
            "pending": [
                {
                    "run": r,
                    "location": loc,
                    "attempt": a,
                    "suspect": t is not None and time.time() - t > self.timeout,
                }
                for r, loc, a, t in pending
            ],
        }

    def command(self, path: str, body: Payload, submit: Callable[[Session], object]) -> Payload:
        """Accept a control request before releasing work to the executor."""
        key = field(body, "run")
        queued: list[Session] = []

        def apply() -> Payload:
            if path == "/start":
                name = field(body, "definition")
                options = body.get("settings", {})
                if (
                    name not in self.workflows
                    or not isinstance(options, dict)
                    or options.keys() - DEFAULTS.keys()
                ):
                    raise ValueError("Unknown workflow or settings")
                if db.execute("select 1 from runs where id=?", (key,)).fetchone():
                    raise RuntimeError("Already started")
                manifest = ExecutionManifest(
                    name, *resolve(options, {}, None), self.workflows[name].objective
                )
                if "replaces" in body:
                    replaced = field(body, "replaces")
                    if type(body["revision"]) is not int:
                        raise ValueError("Invalid revision")
                    session = self.journal.fork(
                        replaced,
                        key,
                        manifest,
                        reason=field(body, "reason"),
                        revision=body["revision"],
                    )
                    db.execute(
                        "update controls set status='cancelled' "
                        "where run=? and status<>'completed'",
                        (replaced,),
                    )
                else:
                    session = self.journal.open(key, manifest)
                db.execute(
                    "insert into controls values(?,?,'running')", (key, encode(body["input"]))
                )
            else:
                status = self.status(db, key)
                if type(body["revision"]) is not int or status["revision"] != body["revision"]:
                    raise RuntimeError("Stale revision")
                if status["status"] in {"completed", "cancelled"}:
                    raise RuntimeError("Terminal run")
                if status["status"] == "running" and path != "/cancel":
                    raise RuntimeError("Already executing")
                session = self.journal.resume(key, body["revision"])
                if path == "/cancel":
                    session.cancel()
                    db.execute("update controls set status='cancelled' where run=?", (key,))
                    return self.status(db, key)
                if path == "/configure":
                    session.configure(body["changes"], reason=field(body, "reason"))
                    return self.status(db, key)
                if path == "/retry":
                    session.retry_pending = True
                elif path == "/reconcile":
                    self.reconcile(db, session, status["pending"], body)
                elif path != "/resume":
                    raise ValueError("Unknown command")
                db.execute("update controls set status='running' where run=?", (key,))
            queued.append(session)
            return self.status(db, key)

        with self.journal.transaction() as db:
            if path == "/status":
                return self.status(db, key)
            response = mutate(db, "client", path, body, apply)
        for session in queued:
            submit(session)
        return response

    def reconcile(
        self, db: sqlite3.Connection, session: Session, pending: list[Payload], body: Payload
    ) -> None:
        """Settle a pending operation of the run or of one of its descendants.

        Without a "raw" reply, the coordinator must already hold the receipt. With one, the
        client answers for the provider, or gives a decision, and must state its evidence.
        """
        owner = body.get("operation_run", session.key)
        location, attempt = field(body, "location"), field(body, "attempt")
        if (owner, location, attempt) not in {
            (item["run"], item["location"], item["attempt"]) for item in pending
        }:
            raise ValueError("Unknown pending operation")
        if owner != session.key:
            (revision,) = db.execute("select revision from runs where id=?", (owner,)).fetchone()
            session = self.journal.resume(owner, revision)
        if "raw" not in body:
            session.accept_receipt(location, attempt)
            return
        usage = body.get("usage", {})
        if not isinstance(usage, dict):
            raise ValueError("Invalid usage")
        session.reconcile(
            location, attempt, OperationResult(body["raw"], usage), field(body, "evidence")
        )

    def advance(self, session: Session, execute: Components) -> None:
        """Run registered application code outside request and storage transactions."""
        with self.journal.transaction() as db:
            manifest, inputs = db.execute(
                "select manifest,input from runs join controls on run=id where id=?", (session.key,)
            ).fetchone()
        try:
            flow = self.workflows[json.loads(manifest)["definition"]]
            if flow.objective != session.objective:
                raise ValueError("The objective of the workflow has changed")
            result = flow.run(session, json.loads(inputs), execute)
            with self.journal.transaction() as db:
                session.complete(result)
                db.execute("update controls set status='completed' where run=?", (session.key,))
        except Exception as exc:
            with self.journal.transaction() as db:
                if db.execute(
                    "select 1 from runs where id=? and generation=?",
                    (session.key, session.generation),
                ).fetchone():
                    with session.change("control", "paused:" + type(exc).__name__):
                        db.execute(
                            "update controls set status='paused' where run=?", (session.key,)
                        )

    def artifact(self, db: sqlite3.Connection, path: str, owner: str, body: Payload) -> Payload:
        """Publish references only after verified content is durable."""
        if path == "/artifacts/put":
            ref = self.artifacts.put(owner, base64.b64decode(body["data"], validate=True))
            db.execute(
                "insert or ignore into artifacts values(?,?,?)", (owner, ref.sha256, ref.size)
            )
            return asdict(ref)
        ref = ArtifactRef(**body["ref"])
        if (
            ref.owner != owner
            or not db.execute(
                "select 1 from artifacts where owner=? and sha=? and size=?",
                (owner, ref.sha256, ref.size),
            ).fetchone()
        ):
            raise PermissionError
        return {"data": base64.b64encode(self.artifacts.read(owner, ref)).decode()}


def main() -> None:
    """Change the audited limits or policies of a saved run, while nothing executes it."""
    from aware.service import ownership

    parser = argparse.ArgumentParser(prog="python -m aware.control", description=main.__doc__)
    parser.add_argument("journal", type=Path, help="the operations.sqlite3 file")
    parser.add_argument("run", help="identifier of the run")
    parser.add_argument("--reason", required=True, help="why, for the run's history")
    for name in CHANGEABLE:
        parser.add_argument("--" + name.replace("_", "-"), default=argparse.SUPPRESS)
    args = vars(parser.parse_args())
    changes = {name: args[name] for name in CHANGEABLE if name in args}
    if not args["journal"].is_file():
        parser.error("no journal at this path")
    try:
        with ownership(args["journal"].parent):
            journal = Journal(args["journal"])
            with journal.transaction() as db:
                row = db.execute("select revision from runs where id=?", (args["run"],)).fetchone()
                if not row:
                    raise ValueError("Unknown run")
                journal.resume(args["run"], row[0]).configure(changes, reason=args["reason"])
    except (ValueError, RuntimeError, PermissionError) as error:
        parser.error(str(error))
    print(f"{args['run']}: {', '.join(changes)} changed. Run the original command to continue.")


if __name__ == "__main__":
    main()

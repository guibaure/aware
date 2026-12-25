"""Authenticated, replayable commands for preinstalled workflows."""

import base64
import json
import sqlite3
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict
from typing import Any

from aware.artifacts import ArtifactRef, Artifacts
from aware.config import DEFAULTS, resolve
from aware.execution import ExecutionManifest, Executor, Journal, Session, digest, encode

Workflow = Callable[[Session, Any, Executor], Any]
Payload = dict[str, Any]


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
        self.timeout = timeout
        self.artifacts = Artifacts(journal.path.parent / "artifacts")

    def status(self, db: sqlite3.Connection, key: str) -> Payload:
        """Report heartbeat expiry as suspicion only."""
        row = db.execute(
            "select status,revision,state from controls join runs on id=run where run=?", (key,)
        ).fetchone()
        if not row:
            raise KeyError(key)
        pending = db.execute(
            """with recursive tree(id) as (select ? union all
          select child from links join tree on tree.id=parent)
          select o.run,o.location,o.attempt,d.heartbeat from operations o
          left join deliveries d on d.attempt=o.attempt
          where o.run in (select id from tree) and o.output is null""",
            (key,),
        ).fetchall()
        return {
            "run": key,
            "status": row[0],
            "revision": row[1],
            "output": json.loads(row[2]) if row[0] == "completed" else None,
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
                cfg, origins = resolve(options, {}, None)
                session = self.journal.open(key, ExecutionManifest(name, cfg, origins))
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
                    session.accept_receipt(field(body, "location"), field(body, "attempt"))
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

    def advance(self, session: Session, execute: Executor) -> None:
        """Run registered application code outside request and storage transactions."""
        with self.journal.transaction() as db:
            manifest, inputs = db.execute(
                "select manifest,input from runs join controls on run=id where id=?", (session.key,)
            ).fetchone()
        try:
            flow = self.workflows[json.loads(manifest)["definition"]]
            result = flow(session, json.loads(inputs), execute)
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

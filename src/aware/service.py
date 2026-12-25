"""Authenticated coordinator for local and TLS workers."""

import json
import secrets
import sqlite3
import ssl
import sys
import time
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Condition, Thread
from typing import Any

from aware.control import Control, Payload, Workflow, field, mutate
from aware.execution import (
    Executor,
    Journal,
    OperationContext,
    OperationResult,
    encode,
    record_receipt,
)
from aware.worker import work

Authorise = Callable[[str, str], bool]
POLL = 30.0  # Seconds without work before a worker must ask again. Its client waits longer.


class Transport:
    """Track active requests in memory, retaining assignment receipts across restarts."""

    address: tuple[str, int]

    def __init__(self, control: Control, component: str):
        self.control = control
        self.journal = control.journal
        self.component = component
        self.condition = Condition()
        self.pending: dict[str, Payload | RuntimeError | None] = {}
        self.polls: dict[str, object] = {}
        self.stopping = False

    def __call__(self, op: OperationContext) -> OperationResult:
        """Submit one attempt to the default component."""
        return self.submit(self.component, op)

    def using(self, component: str) -> Executor:
        """Return an executor for another component that workers have registered."""
        if not component.strip():
            raise ValueError("Missing component")
        return partial(self.submit, component)

    def submit(self, component: str, op: OperationContext) -> OperationResult:
        """Queue one attempt and wait. A timeout never queues a replacement."""
        with self.condition:
            if self.stopping:
                raise RuntimeError("Coordinator stopping")
            with self.journal.transaction() as db:
                row = db.execute(
                    "select generation,revision from runs where id=?", (op.run_id,)
                ).fetchone()
                if row and row[0] != op.generation:
                    raise RuntimeError("Stale owner")
                revision = row[1] if row else 0
                job = {
                    "attempt": op.attempt,
                    "generation": op.generation,
                    "inputs": op.inputs,
                    "component": component,
                    "revision": revision,
                    "lease": secrets.token_urlsafe(32),
                    "run": op.run_id,
                }
                db.execute(
                    "insert into deliveries values(?,?,?,?,NULL,NULL,NULL)",
                    (op.attempt, op.run_id, component, encode(job)),
                )
            self.pending[op.attempt] = None
            self.condition.notify_all()
            try:
                self.condition.wait_for(
                    lambda: self.pending[op.attempt] is not None or self.stopping,
                    timeout=self.control.timeout,
                )
                reply = self.pending[op.attempt]
                if reply is None:
                    raise TimeoutError("Worker timeout")
                if isinstance(reply, RuntimeError):
                    raise reply
                if "error" in reply:
                    raise RuntimeError("Worker failed")
                return OperationResult(reply["raw"], reply["usage"])
            finally:
                del self.pending[op.attempt]

    def claim(self, body: Payload) -> Payload:
        """Issue at most one lease per attempt and replay lost acknowledgements.

        Returns:
            A job, `{"idle": True}` if the worker must ask again, or nothing if the coordinator
            stops. A lost acknowledgement isn't replayed if the run no longer waits for the job.
        """
        worker = field(body, "worker")
        components = body.get("components", ["chat-v1"])
        if not isinstance(components, list) or not all(isinstance(c, str) for c in components):
            raise ValueError("Invalid components")

        def take() -> Payload:
            for attempt in self.pending:
                row = db.execute(
                    "select job,component from deliveries where attempt=? and worker is null",
                    (attempt,),
                ).fetchone()
                if row and row[1] in components:
                    job = dict(json.loads(row[0]))
                    if self._stale(db, job):
                        continue
                    db.execute(
                        "update deliveries set worker=?,heartbeat=? where attempt=?",
                        (worker, time.time(), attempt),
                    )
                    return job
            raise LookupError("No current job")

        deadline, poll = time.monotonic() + POLL, object()
        with self.condition:
            # A worker asks once at a time, so its earlier request has lost its connection.
            self.polls[worker] = poll
            while not self.stopping:
                if self.polls[worker] is not poll:
                    return {"idle": True}
                try:
                    with self.journal.transaction() as db:
                        job = mutate(db, "worker", "/assignment", body, take)
                        return {"idle": True} if self._stale(db, job) else job
                except KeyError:
                    raise
                except LookupError:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        return {"idle": True}
                    self.condition.wait(min(1, left))
            return {}

    def _stale(self, db: sqlite3.Connection, job: Payload) -> bool:
        """Whether nobody waits for a job any more. Stop its executor if its run has moved on."""
        attempt = job["attempt"]
        if attempt not in self.pending or self.pending[attempt] is not None:
            return True
        generation, superseded = db.execute(
            "select generation,exists("
            "select 1 from events where run=runs.id and kind='cancelled'"
            ") or exists("
            "select 1 from attempts a join operations o using(run,location) "
            "where a.id=deliveries.attempt and o.attempt<>a.id"
            ") from deliveries left join runs on runs.id=deliveries.owner where attempt=?",
            (attempt,),
        ).fetchone()
        if superseded or (generation is not None and generation != job["generation"]):
            self.pending[attempt] = RuntimeError("Stale owner")
            self.condition.notify_all()
            return True
        return False

    def receive(self, path: str, body: Payload, role: str) -> Payload:
        """Check a lease before saving a result, heartbeat or run-scoped artifact."""
        with self.condition, self.journal.transaction() as db:
            if role == "worker":
                attempt = field(body, "attempt")
                row = db.execute(
                    "select owner,job,reply from deliveries where attempt=? and worker is not null",
                    (attempt,),
                ).fetchone()
                if not row:
                    raise PermissionError
                owner, job, previous = row
                assigned = json.loads(job)
                if not secrets.compare_digest(field(body, "lease"), assigned["lease"]):
                    raise PermissionError
                revision = assigned["revision"]
            else:
                owner = field(body, "run")
                if "ref" in body and body["ref"].get("owner") != owner:
                    raise PermissionError
                revision = self.control.status(db, owner)["revision"]

            def apply() -> Payload:
                if path != "/artifacts/read" and (
                    type(body["revision"]) is not int or body["revision"] != revision
                ):
                    raise RuntimeError("Stale revision")
                if path == "/result":
                    if "error" in body:
                        result: Payload = {"error": "worker"}
                    else:
                        raw = body["raw"]
                        usage = body.get(
                            "usage", raw.get("usage", {}) if isinstance(raw, dict) else {}
                        )
                        if not isinstance(usage, dict):
                            raise ValueError("Invalid usage")
                        result = {"raw": raw, "usage": usage}
                    if previous is not None and previous != encode(result):
                        raise RuntimeError("Conflicting reply")
                    if (
                        "raw" in result
                        and db.execute(
                            "select 1 from attempts where id=? and run=?", (attempt, owner)
                        ).fetchone()
                    ):
                        record_receipt(db, attempt, OperationResult(result["raw"], result["usage"]))
                    db.execute(
                        "update deliveries set reply=? where attempt=?", (encode(result), attempt)
                    )
                    return {"received": True}
                if role == "worker" and (previous is not None or attempt not in self.pending):
                    raise PermissionError
                if path == "/heartbeat":
                    db.execute(
                        "update deliveries set heartbeat=? where attempt=?", (time.time(), attempt)
                    )
                    return {"received": True}
                return self.control.artifact(db, path, owner, body)

            if path == "/artifacts/read":
                return apply()
            return mutate(db, role, path, body, apply)

    def notify(self, attempt: str) -> None:
        """Wake a waiting executor only after the receipt transaction commits."""
        with self.condition:
            if attempt in self.pending:
                with self.journal.transaction() as db:
                    raw = db.execute(
                        "select reply from deliveries where attempt=?", (attempt,)
                    ).fetchone()[0]
                self.pending[attempt] = json.loads(raw)
                self.condition.notify_all()


@contextmanager
def local_worker(
    model: Any, timeout: int, parallelism: int = 1, *, journal: Journal | None = None
) -> Iterator[Transport]:
    """Start an authenticated loopback coordinator and separate workers."""
    with coordinator(
        model, timeout, parallelism, secrets.token_urlsafe(32), journal=journal
    ) as execute:
        yield execute


@contextmanager
def coordinator(
    model: Any,
    timeout: int,
    parallelism: int,
    token: str,
    address: tuple[str, int] = ("127.0.0.1", 0),
    tls: ssl.SSLContext | None = None,
    *,
    journal: Journal | None = None,
    client_token: str | None = None,
    workflows: Mapping[str, Workflow] | None = None,
    authorise: Authorise | None = None,
    component: str = "chat-v1",
) -> Iterator[Transport]:
    """Serve trusted components. Supply a journal to retain receipts after shutdown."""
    for credential in (token, client_token):
        if credential is not None and (
            len(credential) < 32
            or not credential.isascii()
            or not credential.isprintable()
            or not credential.strip()
        ):
            raise ValueError("Invalid token")
    if client_token == token:
        raise ValueError("Use distinct tokens")
    if tls is None and address[0] != "127.0.0.1":
        raise ValueError("TLS required")
    if tls is not None and model is not None:
        raise ValueError("Provision TLS workers separately")
    if not 1 <= parallelism <= 32 or timeout <= 0:
        raise ValueError("Invalid worker count or timeout")

    def allowed(role: str, provided: str) -> bool:
        if authorise:
            return authorise(role, provided)
        expected = token if role == "worker" else client_token
        return expected is not None and secrets.compare_digest(provided, expected)

    class Handler(BaseHTTPRequestHandler):
        def setup(self) -> None:
            self.request.settimeout(10)
            super().setup()

        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            path = self.path
            role = "worker" if path in {"/result", "/assignment", "/heartbeat"} else "client"
            header = self.headers.get("Authorization", "")
            provided = header.removeprefix("Bearer ")
            if not header.startswith("Bearer ") or not provided.isascii():
                self.send_error(403)
                return
            if path in {"/artifacts/put", "/artifacts/read"} and allowed("worker", provided):
                role = "worker"
            if not allowed(role, provided):
                self.send_error(403)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 8388608:
                    raise ValueError
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError
                if path == "/assignment":
                    response = transport.claim(body)
                elif path in {"/result", "/heartbeat", "/artifacts/put", "/artifacts/read"}:
                    response = transport.receive(path, body, role)
                    if path == "/result":
                        transport.notify(body["attempt"])
                else:
                    response = control.command(
                        path, body, lambda s: pool.submit(control.advance, s, transport)
                    )
            except PermissionError:
                self.send_error(403)
                return
            except (RuntimeError, sqlite3.IntegrityError):
                self.send_error(409)
                return
            except (KeyError, ValueError, TypeError, AttributeError, RecursionError):
                self.send_error(400)
                return
            self.send_response(200 if response else 204)
            self.end_headers()
            if response:
                self.wfile.write(encode(response).encode())

    with ExitStack() as stack:
        if journal is None:
            folder = stack.enter_context(TemporaryDirectory())
            journal = Journal(Path(folder) / "transport.db")
        stack.enter_context(ownership(journal.path.parent))
        control = Control(journal, workflows or {}, timeout)
        with journal.transaction() as db:
            db.execute("update controls set status='interrupted' where status='running'")
        transport = Transport(control, component)
        server = stack.enter_context(ThreadingHTTPServer(address, Handler))
        transport.address = (address[0], server.server_port)
        if tls is not None:
            server.socket = tls.wrap_socket(
                server.socket, server_side=True, do_handshake_on_connect=False
            )
        pool = stack.enter_context(ThreadPoolExecutor(parallelism))
        workers = [
            get_context("spawn").Process(
                target=work, args=(server.server_port, token, model), kwargs={"attached": True}
            )
            for _ in range(parallelism if model is not None else 0)
        ]
        thread = Thread(target=server.serve_forever, args=(0.05,))
        thread.start()
        try:
            for worker in workers:
                worker.start()
            yield transport
        finally:
            with transport.condition:
                transport.stopping = True
                transport.condition.notify_all()
            for worker in workers:
                if worker.pid is not None:
                    worker.join(2)
                    if worker.is_alive():
                        worker.kill()
                        worker.join()
            server.shutdown()
            thread.join()


@contextmanager
def ownership(directory: Path) -> Iterator[None]:
    """Hold an exclusive process lock for one coordinator state directory."""
    with (directory / ".coordinator").open("a+b") as handle:
        try:
            if sys.platform == "win32":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Cannot acquire coordinator lock") from exc
        yield

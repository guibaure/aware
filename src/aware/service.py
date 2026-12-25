"""Local coordinator transport for one preinstalled chat worker."""

import json
import secrets
import ssl
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from multiprocessing import get_context
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Lock, Thread
from typing import Any

from aware.execution import Executor, OperationContext, OperationResult, encode
from aware.worker import work


@contextmanager
def local_worker(model: Any, timeout: int, parallelism: int = 1) -> Iterator[Executor]:
    """Start an authenticated loopback coordinator and a separate worker."""
    with coordinator(model, timeout, parallelism, secrets.token_urlsafe(32)) as execute:
        yield execute


@contextmanager
def coordinator(
    model: Any,
    timeout: int,
    parallelism: int,
    token: str,
    address: tuple[str, int] = ("127.0.0.1", 0),
    tls: ssl.SSLContext | None = None,
) -> Iterator[Executor]:
    """Accept separately provisioned workers with TLS or start local workers."""
    if len(token) < 32 or not token.isascii() or not token.isprintable():
        raise ValueError("Invalid worker token")
    if tls is None and address[0] != "127.0.0.1":
        raise ValueError("TLS required")
    if tls is not None and model is not None:
        raise ValueError("Provision TLS workers separately")
    jobs: Queue[Any] = Queue()
    if not 1 <= parallelism <= 32:
        raise ValueError("Invalid worker count")
    replies: dict[str, Queue[Any]] = {}
    lock = Lock()
    stopping = Event()

    class Handler(BaseHTTPRequestHandler):
        def setup(self) -> None:
            self.request.settimeout(10)
            super().setup()

        def log_message(self, format: str, *args: Any) -> None:
            pass

        def authorised(self) -> bool:
            if secrets.compare_digest(self.headers.get("Authorization", ""), "Bearer " + token):
                return True
            self.send_error(403)
            return False

        def do_GET(self) -> None:
            if not self.authorised():
                return
            if self.path != "/assignment":
                self.send_error(404)
                return
            while not stopping.is_set():
                try:
                    job = jobs.get(timeout=0.25)
                except Empty:
                    continue
                with lock:
                    if job["attempt"] in replies:
                        break
            else:
                job = None
            self.send_response(200 if job else 204)
            self.end_headers()
            if job:
                self.wfile.write(encode(job).encode())

        def do_POST(self) -> None:
            if not self.authorised():
                return
            if self.path != "/result":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 8388608:
                    raise ValueError
                self.connection.settimeout(10)
                result = json.loads(self.rfile.read(length))
                with lock:
                    dest = replies.get(result["attempt"])
                    if dest is None or not dest.empty():
                        self.send_error(409)
                        return
                    dest.put(result)
            except (KeyError, ValueError, TypeError):
                self.send_error(400)
                return
            self.send_response(200)
            self.end_headers()

    def execute(op: OperationContext) -> OperationResult:
        target: Queue[Any] = Queue()
        with lock:
            if op.attempt in replies:
                raise RuntimeError("Duplicate attempt")
            replies[op.attempt] = target
        try:
            jobs.put({"attempt": op.attempt, "inputs": op.inputs, "component": "chat-v1"})
            reply = target.get(timeout=timeout)
        except Empty as exc:
            raise TimeoutError("Worker timeout") from exc
        finally:
            with lock:
                replies.pop(op.attempt, None)
        if reply["attempt"] != op.attempt or "error" in reply:
            raise RuntimeError("Worker failed")
        return OperationResult(reply["raw"], reply["raw"].get("usage", {}))

    with ThreadingHTTPServer(address, Handler) as server:
        if tls is not None:
            server.socket = tls.wrap_socket(
                server.socket, server_side=True, do_handshake_on_connect=False
            )
        workers = [
            get_context("spawn").Process(target=work, args=(server.server_port, token, model))
            for _ in range(parallelism if model is not None else 0)
        ]
        thread = Thread(target=server.serve_forever, args=(0.05,))
        thread.start()
        try:
            for worker in workers:
                worker.start()
            yield execute
        finally:
            stopping.set()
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

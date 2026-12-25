"""Run preinstalled components and deliver receipts over authenticated HTTP."""

import base64
import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from multiprocessing import parent_process
from threading import Event, Thread
from typing import Any
from uuid import uuid4

RECONNECT = (1, 2, 4, 8, 16)  # Seconds between two attempts to ask for work or to deliver it.


class ArtifactClient:
    """The artifacts of the run that a component works for, until the component replies."""

    def __init__(self, send: Callable[[str, dict[str, Any]], dict[str, Any]]):
        self._send = send

    def put(self, data: bytes) -> dict[str, Any]:
        """Publish an artifact, and return the fields of its `ArtifactRef` for the reply."""
        return self._send("/artifacts/put", {"data": base64.b64encode(data).decode()})

    def read(self, ref: Mapping[str, Any]) -> bytes:
        """Read an artifact of the run from the fields of its `ArtifactRef`.

        Raises:
            RuntimeError: If it belongs to another run or doesn't exist.
        """
        return base64.b64decode(self._send("/artifacts/read", {"ref": dict(ref)})["data"])


@dataclass(frozen=True)
class WithArtifacts:
    """Register a component that also receives an `ArtifactClient`, as `artifacts`."""

    run: Callable[..., Any]


def request(
    host: str | None, port: int, token: str, path: str, body: dict[str, Any]
) -> dict[str, Any]:
    """Retry a dropped connection with the same request ID, never the component."""
    data = json.dumps({"request_id": uuid4().hex, **body}, allow_nan=False)
    for remaining in (1, 0):
        conn = (
            HTTPSConnection(host, port, timeout=600)
            if host
            else HTTPConnection("127.0.0.1", port, timeout=600)
        )
        try:
            conn.request(
                "POST",
                path,
                data,
                {"Authorization": "Bearer " + token, "Content-Type": "application/json"},
            )
            with conn.getresponse() as reply:
                if reply.status == 204:
                    return {}
                if reply.status != 200:
                    raise RuntimeError(f"Coordinator returned HTTP {reply.status}")
                return dict(json.loads(reply.read()))
        except (HTTPException, OSError):
            if not remaining:
                raise
        finally:
            conn.close()
    raise RuntimeError("Coordinator unavailable")


def work(
    port: int,
    token: str,
    model: Any,
    host: str | None = None,
    *,
    once: bool = False,
    registry: Mapping[str, Callable[..., Any] | WithArtifacts] | None = None,
    attached: bool = False,
) -> None:
    """Poll without journal access. Only locally registered components may run.

    A component receives the inputs of its operation as keyword arguments.

    Returns when the coordinator stops, and raises if it stays unreachable. An attached worker
    also returns when the process that started it has died, because its model may be obsolete.
    """
    parent = parent_process() if attached else None
    components: dict[str, Callable[..., Any] | WithArtifacts] = (
        dict(registry) if registry is not None else {"chat-v1": model.chat}
    )
    worker = uuid4().hex

    def send(path: str, body: dict[str, Any]) -> dict[str, Any]:
        return request(host, port, token, path, body)

    def insist(path: str, body: dict[str, Any]) -> dict[str, Any]:
        """Wait for a coordinator that restarts. A reply may have been paid for."""
        body = {"request_id": uuid4().hex, **body}
        delays = iter(RECONNECT)
        while path != "/assignment" or parent is None or parent.is_alive():
            try:
                return send(path, body)
            except (HTTPException, OSError):
                delay = next(delays, None)
                if delay is None:
                    raise
                time.sleep(delay)
        return {}

    while True:
        job = insist("/assignment", {"worker": worker, "components": list(components)})
        if not job:
            return
        if "idle" in job:
            continue
        lease = {key: job[key] for key in ("attempt", "revision", "lease")}
        stop = Event()

        def heartbeat(done: Event = stop, auth: dict[str, Any] = lease) -> None:
            while not done.wait(1):
                try:
                    send("/heartbeat", auth)
                except (HTTPException, OSError, RuntimeError):
                    return

        thread = Thread(target=heartbeat, daemon=True)
        thread.start()

        def exchange(
            path: str, body: dict[str, Any], auth: dict[str, Any] = lease
        ) -> dict[str, Any]:
            return insist(path, {**auth, **body})

        try:
            component, inputs = components[job["component"]], job["inputs"]
            if isinstance(component, WithArtifacts):
                component, inputs = component.run, {**inputs, "artifacts": ArtifactClient(exchange)}
            result = {"raw": component(**inputs)}
        except Exception as exc:
            result = {"error": type(exc).__name__}
        finally:
            stop.set()
            thread.join(2)
        insist("/result", {**lease, **result})
        if once:
            return

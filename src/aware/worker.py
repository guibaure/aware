"""Run preinstalled components and deliver receipts over authenticated HTTP."""

import json
import time
from collections.abc import Callable, Mapping
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from threading import Event, Thread
from typing import Any
from uuid import uuid4

RECONNECT = (1, 2, 4, 8, 16)  # Seconds between two attempts to deliver a finished reply.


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
    registry: Mapping[str, Callable[..., Any]] | None = None,
) -> None:
    """Poll without journal access. Only locally registered components may run."""
    components = dict(registry) if registry is not None else {"chat-v1": model.chat}
    worker = uuid4().hex

    def send(path: str, body: dict[str, Any]) -> dict[str, Any]:
        return request(host, port, token, path, body)

    while True:
        job = send("/assignment", {"worker": worker, "components": list(components)})
        if not job:
            return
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
        try:
            result = {"raw": components[job["component"]](**job["inputs"])}
        except Exception as exc:
            result = {"error": type(exc).__name__}
        finally:
            stop.set()
            thread.join(2)
        for delay in (*RECONNECT, None):
            try:
                send("/result", {**lease, **result})
                break
            except (HTTPException, OSError):
                # The reply may have been paid for. Wait for the coordinator to restart.
                if delay is None:
                    raise
                time.sleep(delay)
        if once:
            return

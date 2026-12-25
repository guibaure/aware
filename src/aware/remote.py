"""TLS coordinator configuration and worker client for trusted chat components."""

import os
import ssl
from contextlib import AbstractContextManager
from typing import Any

from aware.execution import Executor, Journal
from aware.service import coordinator
from aware.worker import request, work


def remote_workers(
    timeout: int, parallelism: int, *, journal: Journal | None = None
) -> AbstractContextManager[Executor]:
    """Bind the coordinator with an operator-provided certificate and private key."""
    try:
        address = (os.environ["AWARE_BIND"], int(os.environ["AWARE_PORT"]))
        token = os.environ["AWARE_WORKER_TOKEN"]
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(os.environ["AWARE_CERT"], os.environ["AWARE_KEY"])
    except (KeyError, ValueError, OSError) as exc:
        raise ValueError("Missing or invalid TLS coordinator configuration") from exc
    return coordinator(None, timeout, parallelism, token, address, context, journal=journal)


def serve_worker(host: str, port: int, model: Any, *, once: bool = False) -> None:
    """Poll a TLS coordinator using the system trust store."""
    if not host:
        raise ValueError("Missing coordinator host")
    work(port, os.environ["AWARE_WORKER_TOKEN"], model, host, once=once)


def command(host: str | None, port: int, path: str, body: dict[str, Any]) -> dict[str, Any]:
    """Send a control command over TLS, or loopback HTTP when host is None.

    Supply a stable request_id when resending a mutation after client restart.
    """
    if host == "":
        raise ValueError("Missing coordinator host")
    return request(host, port, os.environ["AWARE_CLIENT_TOKEN"], path, body)

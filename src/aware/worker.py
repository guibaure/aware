"""Run a preinstalled model in a worker process."""

import json
from http.client import HTTPConnection, HTTPSConnection
from typing import Any


def work(port: int, token: str, model: Any, host: str | None = None, *, once: bool = False) -> None:
    """Poll the local coordinator without access to its journal."""
    registry = {"chat-v1": model.chat}
    while True:
        conn = (
            HTTPSConnection(host, port, timeout=600)
            if host
            else HTTPConnection("127.0.0.1", port, timeout=600)
        )
        try:
            conn.request("GET", "/assignment", headers={"Authorization": "Bearer " + token})
            reply = conn.getresponse()
            if reply.status != 200:
                return
            job = json.loads(reply.read())
            try:
                result = {"raw": registry[job["component"]](**job["inputs"])}
            except Exception as exc:
                result = {"error": type(exc).__name__}
            conn.request(
                "POST",
                "/result",
                json.dumps({"attempt": job["attempt"], **result}),
                {"Authorization": "Bearer " + token},
            )
            if conn.getresponse().status != 200 or once:
                return
        finally:
            conn.close()

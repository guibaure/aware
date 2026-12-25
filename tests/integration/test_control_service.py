import json
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from threading import Event

import pytest

from aware import ExecutionManifest, Journal, OperationResult
from aware.config import resolve
from aware.service import coordinator

WORKER = "w" * 32
CLIENT = "c" * 32


def post(address, path, body, token=CLIENT, code=200):
    conn = HTTPConnection(*address, timeout=10)
    try:
        conn.request("POST", path, json.dumps(body), {"Authorization": "Bearer " + token})
        response = conn.getresponse()
        assert response.status == code
        data = response.read()
        return json.loads(data) if code == 200 else None
    finally:
        conn.close()


def test_receipts_restart_and_roles(tmp_path):
    journal = Journal(tmp_path / "db")
    spec = ExecutionManifest("demo", *resolve({}, {}, tmp_path / "none"))
    run = journal.open("job", spec)
    claim = {"request_id": "take", "worker": "one"}
    with (
        coordinator(None, 5, 1, WORKER, journal=journal, client_token=CLIENT) as transport,
        ThreadPoolExecutor(1) as pool,
    ):
        future = pool.submit(run.perform, "chat", {"x": 1}, transport, lambda r: r["x"], model=True)
        address = transport.address
        post(address, "/assignment", claim, code=403)
        job = post(address, "/assignment", claim, WORKER)
        assert job == post(address, "/assignment", claim, WORKER)
        auth = {k: job[k] for k in ("attempt", "lease", "revision")}
        post(address, "/heartbeat", {**auth, "request_id": "tick"}, WORKER)
        post(address, "/heartbeat", {**auth, "request_id": "bad", "lease": "invalid"}, WORKER, 403)
        result = {**auth, "request_id": "reply", "raw": {"x": 2}}
        post(address, "/result", result, WORKER)
        assert future.result() == 2
    with coordinator(None, 5, 1, WORKER, journal=journal, client_token=CLIENT) as transport:
        address = transport.address
        post(address, "/result", result, WORKER)
        post(address, "/result", {**result, "raw": {"x": 5}}, WORKER, 409)
        post(address, "/result", {**result, "request_id": "again"}, WORKER)
    assert run.usage()["calls"] == 1


def test_idempotent_client_and_artifact(tmp_path):
    journal = Journal(tmp_path / "db")
    calls = []
    done = Event()

    def flow(session, inputs, execute):
        calls.append(inputs)
        try:
            return session.perform(
                "double", inputs, lambda op: OperationResult(op.inputs * 2, {}), int
            )
        finally:
            done.set()

    command = {"request_id": "one", "run": "demo", "definition": "double-v1", "input": 5}

    def serve():
        return coordinator(
            None, 3, 1, WORKER, journal=journal, client_token=CLIENT, workflows={"double-v1": flow}
        )

    with serve() as transport:
        address = transport.address
        post(address, "/start", command, WORKER, 403)
        post(address, "/start", {**command, "definition": "bad"}, code=400)
        accepted = post(address, "/start", command)
        assert done.wait(5)
    with serve() as transport:
        address = transport.address
        assert post(address, "/start", command) == accepted
        state = post(address, "/status", {"run": "demo"})
        assert state["status"] == "completed" and state["output"] == 10
        post(address, "/resume", {"run": "demo", "request_id": "bad", "revision": 0}, code=409)
        request = {
            "run": "demo",
            "request_id": "file",
            "revision": state["revision"],
            "data": "YWJj",
        }
        ref = post(address, "/artifacts/put", request)
        assert post(address, "/artifacts/put", request) == ref
        assert post(address, "/artifacts/read", {"run": "demo", "ref": ref})["data"] == "YWJj"
        post(address, "/artifacts/read", {"run": "another", "ref": ref}, code=403)
    assert calls == [5]
    with pytest.raises(ValueError), coordinator(None, 5, 1, WORKER, client_token=WORKER):
        pytest.fail()

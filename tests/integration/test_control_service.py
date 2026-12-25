import json
import sys
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from threading import Event
from time import sleep

import pytest

from aware import ExecutionManifest, Journal, OperationResult
from aware.config import resolve
from aware.control import Workflow
from aware.execution import OperationContext
from aware.service import coordinator
from tests.objectives import OBJECTIVE, RULES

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
    journal = Journal(tmp_path / "db", RULES)
    spec = ExecutionManifest("demo", *resolve({}, {}, tmp_path / "none"), OBJECTIVE)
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
    journal = Journal(tmp_path / "db", RULES)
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
            None,
            3,
            1,
            WORKER,
            journal=journal,
            client_token=CLIENT,
            workflows={"double-v1": Workflow(OBJECTIVE, flow)},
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


def test_a_client_settles_a_pending_child_and_reads_why_a_run_paused(tmp_path):
    from aware import BudgetGrant, DelegationSpec, PendingOperation, schedule

    paused = Event()

    def flow(session, inputs, execute):
        def child(run):
            return run.perform("ask", inputs, lambda op: PendingOperation(op.attempt), int)

        specs = (DelegationSpec("ask-v1", inputs, ("local",), BudgetGrant(0), OBJECTIVE),)
        try:
            return schedule(session, "g", specs, child).children[0].output
        finally:
            paused.set()

    def settled(address):
        for _ in range(100):
            state = post(address, "/status", {"run": "demo"})
            if state["status"] != "running":
                return state
            sleep(0.05)
        pytest.fail("The run did not stop")

    with coordinator(
        None,
        3,
        1,
        WORKER,
        journal=Journal(tmp_path / "db", RULES),
        client_token=CLIENT,
        workflows={"ask-v1": Workflow(OBJECTIVE, flow)},
    ) as transport:
        address = transport.address
        post(
            address,
            "/start",
            {"request_id": "1", "run": "demo", "definition": "ask-v1", "input": {"x": 1}},
        )
        assert paused.wait(5)
        state = settled(address)
        assert (state["status"], state["reason"]) == ("paused", "OperationPendingError")
        (pending,) = state["pending"]
        answer = {
            "run": "demo",
            "revision": state["revision"],
            "operation_run": pending["run"],
            "location": "ask",
            "attempt": pending["attempt"],
        }
        post(address, "/reconcile", {**answer, "request_id": "2"}, code=400)
        post(address, "/reconcile", {**answer, "request_id": "3", "raw": "7"}, code=400)
        decided = {**answer, "request_id": "4", "raw": "7", "evidence": "ticket 5"}
        post(address, "/reconcile", {**decided, "operation_run": "demo"}, code=400)
        post(address, "/reconcile", {**decided, "request_id": "5"})
        state = settled(address)
        assert (state["status"], state["output"], state["reason"]) == ("completed", 7, None)


def test_the_command_raises_a_limit_of_a_saved_run(tmp_path, monkeypatch, capsys):
    from aware.control import main

    journal = Journal(tmp_path / "operations.sqlite3", RULES)
    manifest = ExecutionManifest("v1", *resolve({"max_model_calls": 0}, {}, None), OBJECTIVE)

    def ask():
        return journal.open("p", manifest).perform(
            "ask", {}, lambda op: OperationResult(1, {}), int, model=True
        )

    with pytest.raises(RuntimeError, match="Model call limit"):
        ask()

    def run(*arguments):
        monkeypatch.setattr(sys, "argv", ["control", str(journal.path), *arguments])
        main()

    for invalid in (
        ["p", "--reason", "x"],
        ["p", "--reason", "x", "--max-model-calls", "-1"],
        ["unknown", "--reason", "x", "--max-model-calls", "1"],
    ):
        with pytest.raises(SystemExit):
            run(*invalid)
    with journal.transaction() as db:
        assert db.execute("select revision from runs").fetchone() == (0,)
    run("p", "--reason", "approved", "--max-model-calls", "1")
    assert "max_model_calls changed" in capsys.readouterr().out
    assert ask() == 1


def test_a_replaced_attempt_is_never_assigned(tmp_path):
    journal = Journal(tmp_path / "db", RULES)
    run = journal.open("job", ExecutionManifest("demo", *resolve({}, {}, None), OBJECTIVE))
    with ThreadPoolExecutor(2) as pool:
        with coordinator(None, 30, 1, WORKER, journal=journal) as transport:
            first = pool.submit(run.perform, "ask", {}, transport, str)
            with transport.condition:
                assert transport.condition.wait_for(lambda: transport.pending, 2)
            again = run.perform("ask", {}, lambda op: OperationResult("done", {}), str, retry=True)
            assert again == "done"
            claim = pool.submit(transport.claim, {"request_id": "take", "worker": "one"})
            with pytest.raises(RuntimeError, match="Stale owner"):
                first.result(timeout=2)
        assert claim.result(timeout=2) == {}


@pytest.mark.parametrize("action", ["cancel", "takeover"])
def test_stale_owner_before_assignment(tmp_path, action):
    journal = Journal(tmp_path / "db", RULES)
    spec = ExecutionManifest("demo", *resolve({}, {}, tmp_path / "none"), OBJECTIVE)
    run = journal.open("job", spec)
    op = OperationContext("job", "chat", "attempt", run.generation, {})
    with ThreadPoolExecutor(2) as pool:
        with coordinator(None, 30, 1, WORKER, journal=journal) as transport:
            submitted = pool.submit(transport, op)
            with transport.condition:
                assert transport.condition.wait_for(lambda: op.attempt in transport.pending, 2)
            if action == "cancel":
                run.cancel()
            else:
                journal.open("job", spec)
            claim = pool.submit(transport.claim, {"request_id": "take", "worker": "one"})
            with pytest.raises(RuntimeError, match="Stale owner"):
                submitted.result(timeout=2)
        assert claim.result(timeout=2) == {}


def test_disconnected_start_runs_once(tmp_path):
    journal = Journal(tmp_path / "db", RULES)
    started = Event()
    release = Event()
    calls = []

    def flow(session, inputs, execute):
        calls.append(inputs)
        started.set()
        assert release.wait(5)
        return inputs * 2

    command = {"request_id": "one", "run": "demo", "definition": "double", "input": 5}
    with coordinator(
        None,
        5,
        1,
        WORKER,
        journal=journal,
        client_token=CLIENT,
        workflows={"double": Workflow(OBJECTIVE, flow)},
    ) as transport:
        conn = HTTPConnection(*transport.address, timeout=5)
        try:
            conn.request(
                "POST", "/start", json.dumps(command), {"Authorization": "Bearer " + CLIENT}
            )
            assert started.wait(5)
            conn.close()
            assert post(transport.address, "/start", command)["status"] == "running"
        finally:
            conn.close()
            release.set()
    with coordinator(None, 5, 1, WORKER, journal=journal, client_token=CLIENT) as transport:
        state = post(transport.address, "/status", {"run": "demo"})
        assert state["status"] == "completed" and state["output"] == 10
    assert calls == [5]

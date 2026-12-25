import base64
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from socket import socket
from threading import Event
from time import sleep
from types import SimpleNamespace

import pytest

import aware.service
import aware.worker
from aware import ArtifactRef, ExecutionManifest, Journal, OperationResult
from aware.config import resolve
from aware.control import Workflow
from aware.execution import OperationContext
from aware.service import coordinator
from aware.worker import WithArtifacts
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


def test_an_idle_worker_stays_available(tmp_path, monkeypatch):
    polls = []

    def connect(host, port, timeout):
        polls.append(timeout)
        return HTTPConnection(host, port, timeout=0.5)

    monkeypatch.setattr(aware.worker, "HTTPConnection", connect)
    monkeypatch.setattr(aware.worker, "RECONNECT", ())
    monkeypatch.setattr(aware.service, "POLL", 0.1)
    run = Journal(tmp_path / "db", RULES).open(
        "job", ExecutionManifest("demo", *resolve({}, {}, None), OBJECTIVE)
    )
    components = {"double-v1": lambda x: x * 2}
    with (
        ThreadPoolExecutor(1) as pool,
        coordinator(None, 5, 1, WORKER, journal=run.journal) as transport,
    ):
        port = transport.address[1]
        worker = pool.submit(aware.worker.work, port, WORKER, None, once=True, registry=components)
        for _ in range(200):
            if len(polls) > 12 or worker.done():
                break
            sleep(0.05)
        assert not worker.done()  # It has waited for more than two client timeouts.
        assert run.perform("ask", {"x": 2}, transport.using("double-v1"), int) == 4
        assert worker.result(timeout=2) is None


def test_an_idle_worker_survives_a_restart_of_the_coordinator(tmp_path, monkeypatch):
    monkeypatch.setattr(aware.worker, "RECONNECT", (0.2,) * 20)
    run = Journal(tmp_path / "db", RULES).open(
        "job", ExecutionManifest("demo", *resolve({}, {}, None), OBJECTIVE)
    )
    with socket() as unused:
        unused.bind(("127.0.0.1", 0))
        address = unused.getsockname()
    components = {"double-v1": lambda x: x * 2}
    with ThreadPoolExecutor(1) as pool:
        worker = pool.submit(
            aware.worker.work, address[1], WORKER, None, once=True, registry=components
        )
        sleep(0.5)
        assert not worker.done()
        with coordinator(None, 5, 1, WORKER, address, journal=run.journal) as transport:
            assert run.perform("ask", {"x": 2}, transport.using("double-v1"), int) == 4


def test_a_worker_leaves_with_the_process_that_started_it(monkeypatch):
    dead = SimpleNamespace(is_alive=lambda: False)
    monkeypatch.setattr(aware.worker, "parent_process", lambda: dead)
    monkeypatch.setattr(aware.worker, "request", lambda *_: pytest.fail("It asked for work"))
    aware.worker.work(1, WORKER, None, registry={}, attached=True)


def test_an_abandoned_poll_takes_no_work(tmp_path):
    run = Journal(tmp_path / "db", RULES).open(
        "job", ExecutionManifest("demo", *resolve({}, {}, None), OBJECTIVE)
    )
    with (
        ThreadPoolExecutor(3) as pool,
        coordinator(None, 1, 1, WORKER, journal=run.journal) as transport,
    ):
        abandoned = pool.submit(transport.claim, {"request_id": "old", "worker": "one"})
        with transport.condition:
            assert transport.condition.wait_for(lambda: transport.polls, 2)
        current = pool.submit(transport.claim, {"request_id": "new", "worker": "one"})
        assert abandoned.result(timeout=2) == {"idle": True}
        waiting = pool.submit(run.perform, "ask", {"x": 1}, transport, str)
        assert current.result(timeout=2)["inputs"] == {"x": 1}
        assert isinstance(waiting.exception(timeout=3), TimeoutError)


def test_an_assignment_lost_on_the_way_reaches_the_worker(tmp_path, monkeypatch):
    lost = []

    class Lossy(HTTPConnection):
        def getresponse(self):
            response = super().getresponse()
            if len(lost) < 3:
                lost.append(response.status)
                raise ConnectionResetError
            return response

    monkeypatch.setattr(aware.worker, "HTTPConnection", Lossy)
    monkeypatch.setattr(aware.worker, "RECONNECT", (0.01,) * 5)
    run = Journal(tmp_path / "db", RULES).open(
        "job", ExecutionManifest("demo", *resolve({}, {}, None), OBJECTIVE)
    )
    components = {"double-v1": lambda x: x * 2}
    with (
        ThreadPoolExecutor(2) as pool,
        coordinator(None, 2, 1, WORKER, journal=run.journal) as transport,
    ):
        answer = pool.submit(run.perform, "ask", {"x": 2}, transport.using("double-v1"), int)
        with transport.condition:
            assert transport.condition.wait_for(lambda: transport.pending, 2)
        pool.submit(
            aware.worker.work, transport.address[1], WORKER, None, once=True, registry=components
        )
        assert answer.result(timeout=5) == 4
    assert lost == [200] * 3


@pytest.mark.parametrize("event", ["cancel", "takeover", "timeout", "restart"])
def test_a_lost_assignment_is_not_replayed_once_stale(tmp_path, event):
    journal = Journal(tmp_path / "db", RULES)
    spec = ExecutionManifest("demo", *resolve({}, {}, None), OBJECTIVE)
    run = journal.open("job", spec)
    lost = {"request_id": "take", "worker": "one"}
    timeout = 1 if event == "timeout" else 5
    with ThreadPoolExecutor(1) as pool:
        with coordinator(None, timeout, 1, WORKER, journal=journal) as transport:
            waiting = pool.submit(run.perform, "ask", {}, transport, str)
            job = post(transport.address, "/assignment", lost, WORKER)
            assert post(transport.address, "/assignment", lost, WORKER) == job
            if event == "cancel":
                run.cancel()
            elif event == "takeover":
                journal.open("job", spec)
            elif event == "timeout":
                assert isinstance(waiting.exception(timeout=2), TimeoutError)
            if event != "restart":
                assert post(transport.address, "/assignment", lost, WORKER) == {"idle": True}
                assert waiting.exception(timeout=2)
        if event == "restart":
            with coordinator(None, 5, 1, WORKER, journal=journal) as transport:
                assert post(transport.address, "/assignment", lost, WORKER) == {"idle": True}


def test_a_replaced_attempt_is_not_replayed(tmp_path):
    journal = Journal(tmp_path / "db", RULES)
    run = journal.open("job", ExecutionManifest("demo", *resolve({}, {}, None), OBJECTIVE))
    lost, fresh = ({"request_id": name, "worker": "one"} for name in ("lost", "fresh"))
    with (
        ThreadPoolExecutor(2) as pool,
        coordinator(None, 5, 1, WORKER, journal=journal) as transport,
    ):
        first = pool.submit(run.perform, "ask", {}, transport, str)
        job = post(transport.address, "/assignment", lost, WORKER)
        second = pool.submit(run.perform, "ask", {}, transport, str, retry=True)
        replacement = post(transport.address, "/assignment", fresh, WORKER)
        assert replacement["attempt"] != job["attempt"]
        assert post(transport.address, "/assignment", lost, WORKER) == {"idle": True}
        with pytest.raises(RuntimeError, match="Stale owner"):
            first.result(timeout=2)
        auth = {key: replacement[key] for key in ("attempt", "lease", "revision")}
        post(transport.address, "/result", {**auth, "request_id": "r", "raw": "done"}, WORKER)
        assert second.result(timeout=2) == "done"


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


def test_a_component_reads_and_publishes_the_artifacts_of_its_run(tmp_path):
    session = Journal(tmp_path / "db", RULES).open(
        "job", ExecutionManifest("demo", *resolve({}, {}, None), OBJECTIVE)
    )
    clients = []

    def shout(ref, artifacts):
        clients.append(artifacts)
        with pytest.raises(RuntimeError, match="403"):
            artifacts.read({**ref, "owner": "another"})
        return artifacts.put(artifacts.read(ref).upper())

    with (
        ThreadPoolExecutor(1) as pool,
        coordinator(None, 5, 1, WORKER, journal=session.journal) as transport,
    ):
        files = transport.control.artifacts
        with session.journal.transaction() as db:
            body = {"data": base64.b64encode(b"text").decode()}
            ref = transport.control.artifact(db, "/artifacts/put", "job", body)
        port, components = transport.address[1], {"shout-v1": WithArtifacts(shout)}
        worker = pool.submit(aware.worker.work, port, WORKER, None, once=True, registry=components)
        saved = session.perform("shout", {"ref": ref}, transport.using("shout-v1"), dict)
        worker.result(timeout=5)
        assert files.read("job", ArtifactRef(**saved)) == b"TEXT"
        with pytest.raises(RuntimeError, match="403"):
            clients[0].put(b"The reply has been sent.")

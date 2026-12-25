import json
import sqlite3
import subprocess
import sys
from contextlib import closing

import pytest

from aware.artifacts import Artifacts
from aware.config import resolve
from aware.execution import ExecutionManifest, Journal, OperationResult, Session
from aware.matching import Candidate, CandidateBatch
from aware.matching.filtering import Decision, FilterResult
from aware.prompts import PromptDefinition, render_prompt
from tests.objectives import OBJECTIVE, RULES


def test_resume(tmp_path):
    settings, origins = resolve({}, {}, tmp_path / "none")
    manifest = ExecutionManifest("v1", settings, origins, OBJECTIVE)
    db = Journal(tmp_path / "db", RULES)
    old = db.open("run", manifest)
    current = db.open("run", manifest)
    calls = []

    def invoke(op):
        calls.append(op)
        return OperationResult("1", {})

    with pytest.raises(RuntimeError, match="Stale"):
        old.perform("a", {}, invoke, int)
    with pytest.raises(ZeroDivisionError):
        current.perform("a", {}, invoke, lambda s: 1 / 0)
    for _ in range(2):
        assert db.open("run", manifest).perform("a", {}, invoke, int) == 1
    assert len(calls) == 1
    with pytest.raises(TimeoutError):
        db.open("run", manifest).perform(
            "b", {}, lambda op: (_ for _ in ()).throw(TimeoutError()), int
        )
    with pytest.raises(RuntimeError, match="Uncertain"):
        db.open("run", manifest).perform("b", {}, invoke, int)
    assert db.open("run", manifest).perform("b", {}, invoke, int, retry=True) == 1
    assert len(calls) == 2


def test_storage(tmp_path):
    path = tmp_path / "legacy"
    with closing(sqlite3.connect(path)) as db:
        db.execute("create table old(x)")
    before = path.read_bytes()
    with pytest.raises(ValueError):
        Journal(path, RULES)
    assert path.read_bytes() == before
    store = Artifacts(tmp_path)
    ref = store.put("a", b"data")
    assert store.read("a", ref) == b"data"
    with pytest.raises(PermissionError):
        store.read("b", ref)


def test_inputs(tmp_path):
    file = tmp_path / ".env"
    file.write_text("AWARE_MAX_STEPS=60")
    assert resolve({"max_steps": 80}, {"AWARE_MAX_STEPS": "70"}, file)[0]["max_steps"] == 80
    with pytest.raises(ValueError):
        resolve({}, {"AWARE_MAX_STEPS": ""}, file)
    doc = {
        "revision": "1",
        "messages": [{"role": "user", "parts": [{"fragment": "a"}]}],
        "fragments": {"a": ["hello"]},
    }
    frozen = PromptDefinition.freeze(doc)
    doc["fragments"]["a"] = [{"fragment": "a"}]
    assert "hello" in render_prompt(frozen, {}).messages
    with pytest.raises(ValueError):
        render_prompt(PromptDefinition.freeze(doc), {})
    batch = CandidateBatch((Candidate("x"),))
    log = FilterResult((Decision("x", "indeterminate", "r", "unknown"),))
    assert log.apply(batch, indeterminate="retain").identities == ("x",)
    with pytest.raises(ValueError):
        FilterResult(()).apply(batch, indeterminate="exclude")


@pytest.mark.parametrize("approach", ["agent", "team"])
def test_restart(approach, tmp_path):
    outputs = []
    for mode in ("embedded", "distributed-local"):
        root = tmp_path / mode
        cmd = [
            sys.executable,
            "-m",
            "examples.theorem_agent.run",
            approach,
            "--offline",
            "--limit",
            "1",
            "--review",
            "off",
            "--execution",
            mode,
            "--state-dir",
            str(root),
        ]
        counts = []
        for _ in range(2):
            subprocess.run(cmd, check=True, timeout=30)
            with closing(sqlite3.connect(root / "operations.sqlite3")) as db:
                counts.append(db.execute("select count(*),sum(calls) from runs").fetchone())
            (file,) = (root / "placeholder/runs").glob("*.jsonl")
            row = json.loads(file.read_text())
            outputs.append(row["suggestions"])
            file.unlink()
        assert counts[0] == counts[1] == ((1, 2) if approach == "agent" else (4, 1))
    assert all(o == outputs[0] and len(o) == 10 for o in outputs)


def test_ordered_join_and_budget(tmp_path):
    from aware.agents import BudgetGrant, DelegationSpec, child_session, delegate, finish, join

    cfg, origins = resolve({"max_model_calls": 2}, {}, tmp_path / "none")
    journal = Journal(tmp_path / "db", RULES)
    manifest = ExecutionManifest("group", cfg, origins, OBJECTIVE)
    parent = journal.open("p", manifest)
    specs = tuple(DelegationSpec("v1", i, ("model",), BudgetGrant(1), OBJECTIVE) for i in range(2))
    ids = delegate(parent, "group", specs)
    parent = journal.open("p", manifest)
    assert delegate(parent, "group", specs) == ids
    with pytest.raises(RuntimeError, match="grant"):
        delegate(parent, "overflow", specs)
    assert join(parent, "group") is None
    for i in (1, 0):
        child = child_session(parent, ids[i])
        assert child.settings["context"] == i
        finish(child, i)
        finish(child, i)
    assert [r.output for r in join(parent, "group").children] == [0, 1]


def test_matching_checkpoint():
    from aware import MatchingWorkflow
    from aware.matching.execution import compile_matching_workflow

    records = {"a": "apple", "b": "pear"}
    flow = MatchingWorkflow.lexical()
    definition, tools, codec = compile_matching_workflow(
        flow,
        {"catalogue": records, "catalogue_revision": "1"},
        ExecutionManifest("example", {}, {}, OBJECTIVE),
    )
    state = tools[definition.start].run({"queries": ["apple", "absent"]}, "id")
    restored = codec.decode(codec.encode(state))
    assert restored == state
    assert restored["results"][0].candidates.identities == ("a",)


def test_nested_calls(tmp_path):
    from aware.agents import BudgetGrant, DelegationSpec, child_session, delegate, finish

    cfg, origins = resolve({"max_model_calls": 1}, {}, tmp_path / "none")
    root = Journal(tmp_path / "db", RULES).open(
        "p", ExecutionManifest("v1", cfg, origins, OBJECTIVE)
    )
    specs = (DelegationSpec("v1", {}, ("model",), BudgetGrant(1), OBJECTIVE),)
    child = child_session(root, delegate(root, "a", specs)[0])
    leaf = child_session(child, delegate(child, "b", specs)[0])
    with pytest.raises(RuntimeError, match="Pending children"):
        finish(child, None)
    leaf.perform("x", {}, lambda op: OperationResult(1, {}), int, model=True)
    finish(leaf, 1)
    finish(child, 1)
    with pytest.raises(RuntimeError, match="Closed"):
        delegate(child, "c", specs)
    with pytest.raises(RuntimeError, match="grant"):
        delegate(root, "c", specs)


def test_generated_prompt(tmp_path):
    from aware.prompts import ModelInvocationIdentity, RenderedPrompt, generate_prompt

    cfg, origins = resolve({}, {}, tmp_path / "none")
    session = Journal(tmp_path / "db", RULES).open(
        "p", ExecutionManifest("v1", cfg, origins, OBJECTIVE)
    )
    request = ModelInvocationIdentity(RenderedPrompt("[]", "null"), "demo", "m", "1", "{}")
    calls = []

    def invoke(op):
        calls.append(op)
        return OperationResult(
            {
                "revision": "1",
                "variables": {"x": "integer"},
                "messages": [{"role": "user", "parts": [{"variable": "x"}]}],
            },
            {},
        )

    for _ in range(2):
        result = generate_prompt(session, "meta", request, invoke, {"x": 3})
        assert json.loads(result.messages)[0]["content"] == "3"
    assert len(calls) == 1


def test_sandbox_required(monkeypatch, tmp_path):
    from aware.sandbox import Sandbox

    monkeypatch.setattr("shutil.which", lambda _: None)
    with pytest.raises(RuntimeError, match="gVisor"):
        Sandbox(tmp_path)


def test_worker_pool():
    from concurrent.futures import ThreadPoolExecutor

    from aware.execution import OperationContext
    from aware.service import local_worker
    from examples.theorem_agent.model import Placeholder

    def job(i):
        messages = [{}, {"content": json.dumps({"theorem": str(i)})}]
        return execute(
            OperationContext("a", "chat", str(i), 1, {"messages": messages, "model": "m"})
        ).raw

    with local_worker(Placeholder(), 10, 2) as execute, ThreadPoolExecutor(2) as pool:
        replies = list(pool.map(job, range(4)))
    assert [json.loads(r["choices"][0]["message"]["content"])["search"] for r in replies] == list(
        "0123"
    )


def test_coordinator_guards(tmp_path):
    from aware.service import coordinator, ownership

    with ownership(tmp_path), pytest.raises(RuntimeError, match="lock"), ownership(tmp_path):
        pytest.fail()
    with (
        pytest.raises(ValueError, match="TLS"),
        coordinator(None, 1, 1, "t" * 32, ("192.0.2.1", 0)),
    ):
        pytest.fail()


def test_reconcile_and_cancel(tmp_path):
    from aware.agents import BudgetGrant, DelegationSpec, child_session, delegate

    cfg, origins = resolve({}, {}, tmp_path / "none")
    session = Journal(tmp_path / "db", RULES).open(
        "p", ExecutionManifest("v1", cfg, origins, OBJECTIVE)
    )
    child = child_session(
        session,
        delegate(session, "a", (DelegationSpec("t", {}, ("model",), BudgetGrant(1), OBJECTIVE),))[
            0
        ],
    )
    attempts = []

    def lose(op):
        attempts.append(op.attempt)
        raise TimeoutError

    with pytest.raises(TimeoutError):
        child.perform("a", {}, lose, int, model=True)
    with pytest.raises(ValueError):
        child.reconcile("a", attempts[0], OperationResult(3, {}), "")
    child.reconcile("a", attempts[0], OperationResult(3, {}), "receipt-1")
    assert child.perform("a", {}, lose, int, model=True) == 3
    session.cancel()
    with pytest.raises(RuntimeError, match="cancelled"):
        child.perform("b", {}, lose, int, model=True)
    assert len(attempts) == 1


def test_tls_worker(tmp_path, monkeypatch):
    import secrets
    import shutil
    import socket
    from concurrent.futures import ThreadPoolExecutor

    from aware.execution import OperationContext
    from aware.remote import remote_workers, serve_worker
    from examples.theorem_agent.model import Placeholder

    binary = shutil.which("openssl")
    if not binary:
        pytest.skip("OpenSSL command required")
    cert, key = map(str, (tmp_path / "cert", tmp_path / "key"))
    subprocess.run(
        [
            binary,
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-days",
            "1",
            "-subj",
            "/CN=localhost",
            "-addext",
            "subjectAltName=DNS:localhost",
            "-keyout",
            key,
            "-out",
            cert,
        ],
        check=True,
        capture_output=True,
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    for k, v in {
        "AWARE_BIND": "127.0.0.1",
        "AWARE_PORT": str(port),
        "AWARE_WORKER_TOKEN": secrets.token_hex(32),
        "AWARE_CERT": cert,
        "AWARE_KEY": key,
        "SSL_CERT_FILE": cert,
    }.items():
        monkeypatch.setenv(k, v)
    with ThreadPoolExecutor(1) as pool, remote_workers(5, 1) as call:
        worker = pool.submit(serve_worker, "localhost", port, Placeholder(), once=True)
        result = call(
            OperationContext(
                "x",
                "chat",
                "t",
                1,
                {"model": "m", "messages": [{}, {"content": '{"theorem":"demo"}'}]},
            )
        )
        worker.result(timeout=5)
        assert "demo" in result.raw["choices"][0]["message"]["content"]


def test_representation():
    from aware.matching.filtering import RepresentationUnavailableError, require_representation

    assert require_representation({"entities": []}, "entities") == []
    with pytest.raises(RepresentationUnavailableError):
        require_representation({}, "entities")


def test_review_survives_missing_exports(tmp_path):
    from examples.theorem_agent.review import Reviews

    class Pilot:
        def references(self):
            return {}

    cfg, origins = resolve({}, {}, tmp_path / "none")
    session = Journal(tmp_path / "operations.sqlite3", RULES).open(
        "a", ExecutionManifest("v1", cfg, origins, OBJECTIVE)
    )
    run = {
        "run_id": "a",
        "review": "manual",
        "simulation": True,
        "suggestions": [{"id": "x"}],
        "problem_id": "p",
    }
    session.perform("export", run, lambda op: OperationResult(op.inputs, {}), lambda x: x)
    folder = tmp_path / "placeholder"
    folder.mkdir()
    reviews = Reviews(Pilot(), folder, "Reviewer", "analyst")
    assert reviews.runs() == {"a": run}
    assert reviews.decisions() == {}
    form = {"decision-1": ["accept"]}
    reviews.save(run, form)
    (folder / "decisions.jsonl").unlink()
    assert reviews.decisions()["a"]["x"]["decision"] == "accept"
    with pytest.raises(ValueError, match="Already"):
        reviews.save(run, form)


@pytest.mark.parametrize("cut", ["intent", "reply", "completed"])
def test_crash_boundaries(tmp_path, cut):
    script = r"""
import sys,os
from pathlib import Path
from tests.objectives import OBJECTIVE, RULES
from aware import ExecutionManifest,Journal,OperationResult
from aware.config import resolve
root=Path(sys.argv[1])
cut=sys.argv[2]
cfg,origins=resolve({}, {},root/"none")
session=Journal(root/"db", RULES).open("a",ExecutionManifest("v1",cfg,origins, OBJECTIVE))
def invoke(op):
    with (root/"calls").open("a") as out:
        out.write(op.attempt+"\n")
    if cut=="intent":
        os._exit(17)
    return OperationResult("7",{})
def validate(raw):
    if cut=="reply":
        os._exit(17)
    return int(raw)
session.perform("step",{},invoke,validate,model=True)
os._exit(17)
"""
    assert (
        subprocess.run(
            [sys.executable, "-c", script, str(tmp_path), cut], check=False, timeout=10
        ).returncode
        == 17
    )
    cfg, origins = resolve({}, {}, tmp_path / "none")
    session = Journal(tmp_path / "db", RULES).open(
        "a", ExecutionManifest("v1", cfg, origins, OBJECTIVE)
    )

    def unexpected(op):
        pytest.fail("A physical attempt was repeated")

    if cut == "intent":
        with pytest.raises(RuntimeError, match="Uncertain"):
            session.perform("step", {}, unexpected, int, model=True)
    else:
        assert session.perform("step", {}, unexpected, int, model=True) == 7
    assert len((tmp_path / "calls").read_text().splitlines()) == 1


def test_schedule_partial_group(tmp_path):
    from threading import Barrier

    from aware.agents import BudgetGrant, DelegationSpec, schedule

    settings, origins = resolve({"parallelism": "2"}, {}, tmp_path / "none")
    manifest = ExecutionManifest("parallel", settings, origins, OBJECTIVE)
    db = Journal(tmp_path / "db", RULES)
    parent = db.open("parent", manifest)
    specs = tuple(
        DelegationSpec("task", i, ("local",), BudgetGrant(0), OBJECTIVE) for i in range(2)
    )
    barrier = Barrier(2, timeout=5)

    def interrupted(child):
        barrier.wait()
        if child.settings["context"] == 0:
            raise RuntimeError("interrupted")
        return "second"

    with pytest.raises(RuntimeError, match="interrupted"):
        schedule(parent, "tasks", specs, interrupted)
    current = db.open("parent", manifest)
    with pytest.raises(RuntimeError, match="Stale owner"):
        schedule(parent, "tasks", specs, lambda _: pytest.fail())

    def recover(child):
        assert child.settings["context"] == 0
        return "first"

    result = schedule(current, "tasks", specs, recover)
    assert [item.output for item in result.children] == ["first", "second"]
    assert schedule(current, "tasks", specs, lambda _: pytest.fail()) == result


@pytest.mark.parametrize("adopted", [False, True], ids=["received", "already-published"])
def test_a_reply_that_arrives_just_before_a_retry_is_used(tmp_path, monkeypatch, adopted):
    journal = Journal(tmp_path / "ops", RULES)
    session = journal.open("p", ExecutionManifest("v1", *resolve({}, {}, None), OBJECTIVE))

    def lose(op):
        raise TimeoutError

    def ask(**options):
        return session.perform("ask", {}, lambda op: pytest.fail(), str, model=True, **options)

    with pytest.raises(TimeoutError):
        session.perform("ask", {}, lose, str, model=True)
    attempt = Session._attempt

    def deliver_first(self, *arguments):
        with journal.transaction() as db:
            (lost,) = db.execute("select id from attempts").fetchone()
        journal.receipt(lost, OperationResult("late", {}))
        if adopted:
            assert ask() == "late"
        return attempt(self, *arguments)

    monkeypatch.setattr(Session, "_attempt", deliver_first)
    assert ask(retry=True) == "late"
    assert session.usage()["calls"] == 1


def test_a_replaced_attempt_publishes_nothing(tmp_path):
    journal = Journal(tmp_path / "ops", RULES)
    session = journal.open("p", ExecutionManifest("v1", *resolve({}, {}, None), OBJECTIVE))
    committed = []

    def refuse(raw):
        raise ValueError("Unusable")

    def replaced_meanwhile(raw):
        with pytest.raises(ValueError, match="Unusable"):
            session.perform("ask", {}, lambda op: OperationResult("new", {}), refuse, retry=True)
        return raw

    with pytest.raises(RuntimeError, match="Stale attempt"):
        session.perform(
            "ask",
            {},
            lambda op: OperationResult("old", {}),
            replaced_meanwhile,
            commit=lambda db, output: committed.append(output),
        )
    assert committed == []
    with journal.transaction() as db:
        assert db.execute("select state from runs").fetchone() == (None,)
    assert session.perform("ask", {}, lambda op: pytest.fail(), str) == "new"

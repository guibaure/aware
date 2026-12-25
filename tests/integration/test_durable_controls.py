import base64
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from threading import Barrier
from unittest.mock import Mock

import pytest

from aware import (
    ActionPolicy,
    ExecutionManifest,
    Journal,
    OperationResult,
    SQLiteRunStore,
    Step,
    WorkflowDefinition,
    WorkflowRunner,
    WorkflowTool,
)
from aware.config import resolve
from aware.control import Control
from aware.execution import digest
from tests.objectives import OBJECTIVE, RULES


def manifest(path, **options):
    return ExecutionManifest("demo-v1", *resolve(options, {}, path / "absent"), OBJECTIVE)


def test_empty_provider_setting_overrides_file(tmp_path, monkeypatch):
    from examples.theorem_agent.model import connect, settings

    file = tmp_path / ".env"
    file.write_text(
        "MODEL_API_KEY=private-key\nMODEL_BASE_URL=https://example.org\nAGENT_MODEL=test"
    )
    monkeypatch.setenv("MODEL_API_KEY", "")
    monkeypatch.delenv("MODEL_BASE_URL", raising=False)
    monkeypatch.delenv("AGENT_MODEL", raising=False)
    with pytest.raises(ValueError, match="MODEL_API_KEY") as error:
        connect(settings(file))
    assert "private-key" not in str(error.value)
    for invalid in [None, "", " ", "9" * 5000]:
        with pytest.raises(ValueError, match="AWARE_TIMEOUT"):
            resolve({"timeout": invalid}, {}, file)


def test_late_reply_is_evidence_only(tmp_path):
    db = Journal(tmp_path / "ops", RULES)
    spec = manifest(tmp_path)
    old = db.open("job", spec)
    sync = Barrier(2, timeout=5)

    def invoke(op):
        sync.wait()
        sync.wait()
        return OperationResult(42, {"tokens": 7})

    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(old.perform, "a", {}, invoke, int, model=True)
        sync.wait()
        current = db.open("job", spec)
        sync.wait()
        with pytest.raises(RuntimeError, match="Stale"):
            future.result()
    with db.transaction() as con:
        assert con.execute("select raw,output from operations").fetchone() == (None, None)
        assert con.execute("select kind from events").fetchall() == [("intent",)]
        attempt, raw, usage = con.execute("select id, raw, usage from attempts").fetchone()
        assert raw == "42" and json.loads(usage) == {"tokens": 7}
    current.accept_receipt("a", attempt)
    assert current.perform("a", {}, lambda _: pytest.fail(), int, model=True) == 42
    assert current.usage()["calls"] == 1


def test_policy_change_and_rerun(tmp_path):
    db = Journal(tmp_path / "db", RULES)
    spec = manifest(tmp_path, max_model_calls=0)
    run = db.open("job", spec)
    run.settings["max_model_calls"] = 100
    with pytest.raises(RuntimeError, match="settings"):
        run.perform("a", {}, lambda _: pytest.fail(), int, model=True)
    run = db.open("job", spec)
    with pytest.raises(ValueError):
        run.configure({"max_model_calls": -1}, reason="bad")
    run.configure({"max_model_calls": 1}, reason="approved")
    run.perform("a", {}, lambda _: OperationResult(8, {}), int, model=True)
    run.complete(8)
    with pytest.raises(RuntimeError):
        run.perform("b", {}, lambda _: pytest.fail(), int)
    rerun = run.rerun("replacement")
    assert rerun.perform("a", {}, lambda _: OperationResult(9, {}), int, model=True) == 9
    with db.transaction() as con:
        assert con.execute("select state from runs where id='job'").fetchone() == ("8",)
        assert con.execute(
            "select predecessor from lineage where run='replacement'"
        ).fetchone() == ("job",)
        assert con.execute("select reason from policy_changes").fetchone() == ("approved",)


def test_only_the_rerun_adopts_an_artifact(tmp_path):
    journal = Journal(tmp_path / "db", RULES)
    control = Control(journal, {}, 5)
    run = journal.open("job", manifest(tmp_path))
    ref = control.artifacts.put("job", b"proof")
    run.complete(1)
    rerun = run.rerun("again")
    with pytest.raises(PermissionError):
        control.artifacts.adopt(journal.open("other", manifest(tmp_path)), ref)
    copy = control.artifacts.adopt(rerun, ref)
    with journal.transaction() as db:
        saved = control.artifact(db, "/artifacts/read", "again", {"ref": asdict(copy)})
    assert base64.b64decode(saved["data"]) == b"proof"
    assert control.artifacts.read("job", ref) == b"proof"
    (tmp_path / "artifacts" / digest("job") / ref.sha256).write_bytes(b"wrong")
    with pytest.raises(ValueError, match="mismatch"):
        control.artifacts.adopt(rerun, ref)


def test_atomic_transition_and_pending(tmp_path):
    from aware import PendingOperation, Step, WorkflowDefinition, WorkflowRunner, WorkflowTool
    from aware.execution import OperationPendingError

    journal = Journal(tmp_path / "ops", RULES)
    spec = manifest(tmp_path)
    session = journal.open("root", spec)
    with pytest.raises(OperationPendingError):
        session.perform("remote", {}, lambda op: PendingOperation(op.attempt), int)
    with journal.transaction() as con:
        attempt = con.execute("select attempt from operations").fetchone()[0]
    journal.receipt(attempt, OperationResult("5", {}))
    assert session.perform("remote", {}, lambda _: pytest.fail(), int) == 5
    calls = []

    def increment(state, key):
        calls.append(key)
        return state + 1

    def runner():
        return WorkflowRunner(
            {"inc": WorkflowTool("inc", increment)},
            session=journal.open("root", spec),
            definition=WorkflowDefinition("v1", (Step("x", "inc"),), "x", OBJECTIVE),
        )

    with journal.transaction() as con:
        con.execute("""create trigger crash before insert on transitions
        when new.data like '%completed%' begin select raise(abort,'crash'); end""")
    assert runner().start(1).status == "failed"
    with journal.transaction() as con:
        con.execute("drop trigger crash")
        assert con.execute(
            "select output from operations where location='tool/0/inc'"
        ).fetchone() == (None,)
    assert runner().resume("root", resolution="retry").state == 2
    assert len(calls) == 1


def test_pending_children_resume_without_worker(tmp_path):
    from aware import (
        BudgetGrant,
        Delegate,
        DelegationSpec,
        Join,
        Step,
        WorkflowDefinition,
        WorkflowRunner,
    )
    from aware.agents import child_session, finish

    spec = manifest(tmp_path)
    db = Journal(tmp_path / "db", RULES)

    def runner(session):
        return WorkflowRunner(
            {
                "spawn": Delegate(
                    lambda n: (DelegationSpec("task", n, ("local",), BudgetGrant(0), OBJECTIVE),)
                ).tool("spawn"),
                "collect": Join(lambda n, results: results.children[0].output).tool("collect"),
            },
            definition=WorkflowDefinition(
                "v1",
                (Step("spawn", "spawn", "collect"), Step("collect", "collect")),
                "spawn",
                OBJECTIVE,
            ),
            session=session,
        )

    session = db.open("p", spec)
    assert runner(session).start(4).status == "waiting_children"
    with db.transaction() as con:
        child_id = con.execute("select child from links").fetchone()[0]
    finish(child_session(session, child_id), 5)
    result = runner(db.open("p", spec)).resume("p")
    assert result.status == "completed" and result.state == 5


def test_resume_claim_checks_revision(tmp_path):
    journal = Journal(tmp_path / "ops", RULES)
    original = journal.open("a", manifest(tmp_path))

    def claim(_):
        try:
            return journal.resume("a", original.revision)
        except RuntimeError:
            return None

    with ThreadPoolExecutor(2) as pool:
        assert sum(r is not None for r in pool.map(claim, range(2))) == 1


def test_meta_prompt_revalidate_and_specialise(tmp_path):
    from aware.prompts import ModelInvocationIdentity, RenderedPrompt, generate_prompt

    journal = Journal(tmp_path / "ops", RULES)
    spec = manifest(tmp_path)
    identity = ModelInvocationIdentity(RenderedPrompt("[]", "null"), "provider", "demo", "r1", "{}")
    calls = []

    def invoke(op):
        calls.append(op)
        return OperationResult(
            {
                "revision": "1",
                "variables": {"name": "string"},
                "messages": [{"role": "user", "parts": [{"fragment": "hello"}]}],
                "fragments": {"hello": ["Hello ", {"variable": "name"}]},
            },
            {},
        )

    with pytest.raises(ValueError):
        generate_prompt(journal.open("root", spec), "generate", identity, invoke, {"name": 0})
    for name in ("Zoe", "Ari"):
        prompt = generate_prompt(
            journal.open("root", spec), "generate", identity, invoke, {"name": name}
        )
        assert json.loads(prompt.messages)[0]["content"] == f"Hello {name}"
    for changed in (
        replace(identity, prompt=replace(identity.prompt, schema='{"type":"object"}')),
        replace(identity, model="other"),
        replace(identity, revision="r2"),
        replace(identity, parameters='{"temperature":0}'),
    ):
        with pytest.raises(ValueError, match="Operation input changed"):
            generate_prompt(
                journal.open("root", spec), "generate", changed, invoke, {"name": "Ari"}
            )
    assert len(calls) == 1


def test_a_generated_prompt_survives_a_crash_and_a_refusal(tmp_path):
    from aware.prompts import ModelInvocationIdentity, RenderedPrompt, generate_prompt

    journal = Journal(tmp_path / "ops", RULES)
    identity = ModelInvocationIdentity(RenderedPrompt("[]", "null"), "provider", "demo", "r1", "{}")
    definition = {
        "revision": "1",
        "messages": [{"role": "user", "parts": ["Hello"]}],
        "schema": {"type": "unknown"},
    }

    def generate(invoke, check=None):
        session = journal.open("root", manifest(tmp_path))
        return generate_prompt(session, "generate", identity, invoke, {}, check)

    with journal.transaction() as db:
        db.execute("""create trigger crash before update of output on operations
        when new.output is not null begin select raise(abort,'crash'); end""")
    with pytest.raises(sqlite3.IntegrityError, match="crash"):
        generate(lambda op: OperationResult(definition, {}))
    with journal.transaction() as db:
        db.execute("drop trigger crash")

    def refuse(prompt):
        raise ValueError(f"Not a JSON Schema: {prompt.schema}")

    with pytest.raises(ValueError, match="Not a JSON Schema"):
        generate(pytest.fail, refuse)
    checked = []
    prompt = generate(pytest.fail, checked.append)
    assert checked == [prompt] == [generate(pytest.fail, refuse)]
    assert journal.open("root", manifest(tmp_path)).usage()["calls"] == 1


@pytest.mark.parametrize(
    "part", [{"fragment": "missing"}, {"variable": []}, {"variable": "unknown"}]
)
def test_bad_prompt_segments(part):
    from aware import PromptDefinition, render_prompt

    with pytest.raises(ValueError):
        render_prompt(
            PromptDefinition.freeze(
                {"revision": "1", "messages": [{"role": "user", "parts": [part]}]}
            ),
            {},
        )


def test_three_model_roles_and_budget(tmp_path):
    from examples.math_results_pilot.pilot import DATA, load_pilot
    from examples.theorem_agent import agent
    from examples.theorem_agent.durable import team
    from examples.theorem_agent.model import Placeholder

    settings, origins = resolve(
        {
            "researcher_model": "research",
            "critic_model": "critique",
            "ranker_model": "rank",
            "max_model_calls": 3,
        },
        {},
        None,
    )
    settings["simulation"] = False
    spec = ExecutionManifest("three", settings, origins, agent.OBJECTIVE)
    db = Journal(tmp_path / "db", agent.RULES)
    pilot = load_pilot(DATA)
    seen = []

    def execute(op):
        seen.append(op.inputs["model"])
        return OperationResult(Placeholder().chat(**op.inputs), {"prompt_tokens": 4})

    for _ in range(2):
        session = db.open("p", spec)
        result = team(pilot, "math-001", session, execute)
        assert len(result["suggestions"]) == 10
        assert session.usage()["usage"] == {"prompt_tokens": 12}
    assert seen == ["research", "rank", "critique"]


@pytest.mark.parametrize("separate", [False, True])
@pytest.mark.parametrize("known", [False, True])
def test_a_known_effect_leaves_nothing_pending(tmp_path, separate, known):
    journal, spec, sent = Journal(tmp_path / "ops", RULES), manifest(tmp_path), []

    def send(state, key):
        sent.append(key)
        raise ConnectionError("lost")

    def runner(session):
        tool = WorkflowTool("send", send, external_effect=True)
        flow = WorkflowDefinition("w", (Step("s", "send"),), "s", OBJECTIVE)
        store = SQLiteRunStore(tmp_path / "runs") if separate else None
        policies = {"send": ActionPolicy.AUTOMATIC}
        return WorkflowRunner(
            {"send": tool}, store, definition=flow, policies=policies, session=session
        )

    assert runner(journal.open("p", spec)).start({"sent": False}).status == "uncertain"
    session = journal.open("p", spec)
    if known:  # The reply is in the journal, so nobody has to state the outcome.
        (_, location, attempt), *_ = session.context().uncertain
        session.reconcile(location, attempt, OperationResult('{"sent":true}', {}), "provider log")
        with pytest.raises(ValueError, match="saved"):
            runner(session).resume("p", resolution="completed", completed_state={"sent": True})
        result = runner(session).resume("p", resolution="retry")
    else:
        result = runner(session).resume("p", resolution="completed", completed_state={"sent": True})
        assert result.trace[-1]["outcome"] == "resolved_completed"
    assert (result.status, result.state, len(sent)) == ("completed", {"sent": True}, 1)
    assert session.context().uncertain == ()
    session.complete(result.state)


@pytest.mark.parametrize("table", ["operations", "transitions"])
def test_a_known_effect_and_its_transition_are_saved_together(tmp_path, table):
    journal, spec, sent = Journal(tmp_path / "ops", RULES), manifest(tmp_path), []

    def send(state, key):
        sent.append(key)
        raise ConnectionError("lost")

    def runner():
        return WorkflowRunner(
            {"send": WorkflowTool("send", send, external_effect=True)},
            definition=WorkflowDefinition(
                "w", (Step("s", "send", "t"), Step("t", "send")), "s", OBJECTIVE
            ),
            policies={"send": ActionPolicy.APPROVAL},
            session=journal.open("p", spec),
        )

    runner().start(0)
    assert runner().resume("p", approve=True).status == "uncertain"
    with journal.transaction() as db:
        event = "update of output on operations" if table == "operations" else "insert on events"
        when = "new.output is not null" if table == "operations" else "new.kind='completed'"
        db.execute(
            f"create trigger crash before {event} when {when} "
            "begin select raise(abort,'crash'); end"
        )
    with pytest.raises(sqlite3.IntegrityError, match="crash"):
        runner().resume("p", resolution="completed", completed_state=1)
    with journal.transaction() as db:
        db.execute("drop trigger crash")
        assert db.execute("select output from operations").fetchone() == (None,)
    result = runner().resume("p", resolution="retry")
    assert (result.status, result.state, len(sent)) == ("awaiting_approval", 1, 1)


def test_a_durable_step_settles_its_own_operations(tmp_path):
    session = Journal(tmp_path / "ops", RULES).open("p", manifest(tmp_path))
    lose = Mock(side_effect=ConnectionError("lost"))

    def step(state, key, session):
        return session.perform("ask", {}, lose, str, model=True)

    tool = WorkflowTool("ask", lambda state, key: state, external_effect=True, durable=step)
    flow = WorkflowDefinition("w", (Step("s", "ask"),), "s", OBJECTIVE)
    policies = {"ask": ActionPolicy.AUTOMATIC}
    runner = WorkflowRunner({"ask": tool}, definition=flow, policies=policies, session=session)
    assert runner.start("q").status == "uncertain"
    with pytest.raises(ValueError, match="Reconcile the operation 'ask'"):
        runner.resume("p", resolution="completed", completed_state="a")
    ((_, location, attempt),) = session.context().uncertain
    session.reconcile(location, attempt, OperationResult("a", {}), "provider log")
    result = runner.resume("p", resolution="retry")
    assert (result.status, result.state) == ("completed", "a")
    lose.assert_called_once()

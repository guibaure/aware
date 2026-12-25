import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from threading import Barrier
from unittest.mock import Mock

import pytest

from aware import (
    Action,
    Artifacts,
    BudgetGrant,
    Delegate,
    DelegationSpec,
    ExecutionManifest,
    Group,
    Intent,
    Join,
    Journal,
    ObjectiveSpec,
    OperationPendingError,
    OperationResult,
    PendingOperation,
    ResolutionResult,
    StaleDecisionError,
    Step,
    Subworkflow,
    WorkflowDefinition,
    WorkflowRunner,
    WorkflowTool,
    assess,
    child_session,
    decide,
    decision_history,
    delegate,
    fail,
    finish,
    join,
    schedule,
    settle,
)
from aware.config import DEFAULTS
from aware.control import Control, Workflow
from tests.objectives import OBJECTIVE, RULES

CHILD = DelegationSpec("critic", {}, ("local", "model"), BudgetGrant(2), OBJECTIVE)
ASK = Action("ask", "need evidence", reserves=Intent("ask", {}, model=True))
STOP = Action("stop", "done")
WAIT = Action("wait", "pending", wait=True)
MANIFEST = ExecutionManifest("v1", dict(DEFAULTS), {}, OBJECTIVE)


@pytest.fixture
def journal(tmp_path):
    return Journal(
        tmp_path / "runs", {**RULES, "safe": lambda context, action: action.name != "unsafe"}
    )


def observe(session):
    result = session.perform("read", {}, lambda op: OperationResult("fact", {}), str)
    return session.observe("report", "claim", result, source="read", limits=("partial",))


@pytest.mark.parametrize("kind", ["service", "manifest", "child"])
@pytest.mark.parametrize("invalid", ["unknown", "empty"])
def test_invalid_objective_prevents_registration_or_creation(journal, kind, invalid):
    bad = ObjectiveSpec("invalid", {"ok": "missing"})
    parent = journal.open("p", MANIFEST)
    with pytest.raises((TypeError, ValueError)):
        if invalid == "empty":
            # A frozen objective must keep its last mandatory criterion or fail validation.
            del bad.criteria["ok"]
        if kind == "service":
            Control(journal, {"flow": Workflow(bad, pytest.fail)}, 10)
        elif kind == "manifest":
            journal.open("invalid", replace(MANIFEST, objective=bad))
        else:
            delegate(parent, "group", (CHILD, replace(CHILD, objective=bad)))
    journal.open("invalid", MANIFEST)
    with pytest.raises(KeyError):
        join(parent, "group")
    assert parent.context().reserved == 0
    parent.complete("done")


def test_child_closes_during_proposal(journal):
    parent = journal.open("p", MANIFEST)
    (key,) = delegate(parent, "g", (CHILD,))
    child = child_session(parent, key)
    item = observe(child)
    seen = []

    def propose(context):
        seen.append(context.observations)
        if not context.observations:
            finish(child, "answer")
            return (ASK,)
        return (Action("accept", "verified", (item.identity,)),)

    saved = decide(parent, "next", "policy", propose)
    assert seen == [(), (item,)]
    assert saved.action == "accept"
    assert decision_history(parent) == (saved,)
    assert parent.context().reserved == 0
    parent.complete("answer")


def test_late_receipt_changes_context_without_repeating_model_proposal(journal):
    session = journal.open("p", MANIFEST)
    with pytest.raises(OperationPendingError):
        session.perform("pending", {}, lambda op: PendingOperation(op.attempt), str, model=True)
    uncertain = session.context().uncertain
    send = Mock(return_value=OperationResult("stop", {}))
    seen = []

    def choose():
        name = session.perform("policy", {}, send, str, model=True)

        def propose(context):
            seen.append(context.uncertain)
            if context.uncertain:
                journal.receipt(uncertain[0][2], OperationResult("late", {}))
                return (ASK,)
            return (Action(name, "model"),)

        return decide(session, "next", "policy", propose)

    saved = choose()
    assert seen == [uncertain, ()]
    assert saved.action == "stop"
    assert decision_history(session) == (saved,)
    assert choose() == saved
    send.assert_called_once()


def test_evidence_is_private_until_a_direct_child_closes(journal):
    parent = journal.open("p", MANIFEST)
    foreign = observe(journal.open("other", MANIFEST))
    (key,) = delegate(parent, "g", (CHILD,))
    child = child_session(parent, key)
    item = observe(child)
    assert parent.observations() == ()
    with pytest.raises(ValueError):
        parent.observe("report", "claim", "fact", source=key)
    actions = (
        Action("foreign", "read", (foreign.identity,)),
        Action("child", "read", (item.identity,)),
        STOP,
    )
    saved = decide(parent, "next", "policy", lambda _: actions)
    assert saved.refused == {"foreign": "evidence", "child": "evidence"}
    finish(child, None)
    joined = join(parent, "g")
    (result,) = joined.children
    assert (result.status, result.acceptance.verdict) == ("completed", "not_satisfied")
    assert joined.observations == result.observations == (item.identity,)
    assert parent.observations() == (item,)
    assert decide(parent, "again", "policy", lambda _: actions).action == "child"


@pytest.mark.parametrize(
    ("options", "rule"),
    [
        ({"capabilities": ["local"]}, "capabilities"),
        ({"deadline": 1}, "deadline"),
        ({"max_model_calls": 0}, "budget"),
    ],
)
def test_no_admissible_work_leaves_no_reservation(journal, options, rule):
    session = journal.open("p", replace(MANIFEST, settings={**DEFAULTS, **options}))
    group = Action("delegate", "review", reserves=Group("g", (CHILD,)))
    with pytest.raises(RuntimeError):
        decide(session, "next", "policy", lambda _: (ASK, group))
    assert decision_history(session) == ()
    assert session.context().reserved == 0
    saved = decide(session, "next", "policy", lambda _: (ASK, group, STOP))
    assert saved.action == "stop"
    assert saved.refused == {"ask": rule, "delegate": rule}
    session.complete("done")


def test_child_must_obey_parent_constraint(journal):
    objective = replace(OBJECTIVE, constraints=("safe",))
    parent = journal.open("p", replace(MANIFEST, objective=objective))
    group = Action("delegate", "review", reserves=Group("g", (CHILD,)))
    saved = decide(parent, "next", "policy", lambda _: (group,))
    assert saved.reserved == delegate(parent, "g", (CHILD,))
    child = child_session(parent, saved.reserved[0])
    assert child.objective.parent == objective.identity
    result = decide(child, "next", "policy", lambda _: (replace(ASK, name="unsafe"), STOP))
    assert result.refused == {"unsafe": "safe"}
    assert child.context().reserved == 0


@pytest.mark.parametrize("linked", [False, True])
def test_competing_sessions_commit_only_once(journal, linked):
    manifest = replace(MANIFEST, settings={**DEFAULTS, "max_model_calls": 1})
    first = journal.open("root", manifest)
    if linked:
        first = journal.fork("root", "a", manifest, reason="a")
        second = journal.fork("root", "b", manifest, reason="b")
    else:
        second = journal.open("root", manifest)
    barrier = Barrier(2, timeout=5)

    def compete(session):
        def propose(context):
            if context.left:
                barrier.wait()
            return (ASK,) if linked else (STOP,)

        try:
            return decide(session, str(session.generation), "policy", propose)
        except RuntimeError:
            return None

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(compete, (first, second)))
    assert results.count(None) == 1
    history = decision_history(first)
    if linked:
        history += decision_history(second)
        assert first.context().reserved == second.context().reserved == 1
    assert len(history) == 1


def test_reservation_survives_restart_and_excludes_plain_calls(journal):
    manifest = replace(MANIFEST, settings={**DEFAULTS, "max_model_calls": 1})
    session = journal.open("p", manifest)
    saved = decide(session, "next", "policy", lambda _: (ASK,))
    assert saved.reserved == ("ask",)
    assert session.context().left == 0
    resumed = Journal(journal.path, RULES).open("p", manifest)
    assert decide(resumed, "next", "policy", pytest.fail) == saved
    send = Mock(return_value=OperationResult("reply", {}))
    start = Barrier(2, timeout=5)

    def call(location):
        start.wait()
        return resumed.perform(location, {}, send, str, model=True)

    with ThreadPoolExecutor(2) as pool:
        plain = pool.submit(call, "plain")
        reserved = pool.submit(call, "ask")
        with pytest.raises(RuntimeError):
            plain.result()
        assert reserved.result() == "reply"
    assert resumed.perform("ask", {}, send, str, model=True) == "reply"
    send.assert_called_once()
    assert send.call_args.args[0].location == "ask"
    assert (resumed.context().used, resumed.context().reserved) == (1, 0)


@pytest.mark.parametrize("work", [Intent("ask", {}, True), Group("g", (CHILD,))])
def test_encoding_failure_rolls_back_all_work(journal, work):
    parent = journal.open("p", MANIFEST)
    # An unpaired surrogate cannot be written as UTF-8 in the decision event.
    action = Action("ask\ud800", "review", reserves=work)
    with pytest.raises(ValueError):
        decide(parent, "next", "policy", lambda _: (action,))
    assert decision_history(parent) == ()
    assert parent.context().reserved == 0
    with pytest.raises(KeyError):
        join(parent, "g")
    parent.complete("no outstanding operations")


@pytest.mark.parametrize("deadline", [False, True])
def test_wait_is_reconsidered_only_on_change(journal, monkeypatch, deadline):
    monkeypatch.setattr(time, "time", lambda: 10)
    session = journal.open("p", replace(MANIFEST, settings={**DEFAULTS, "deadline": 20}))
    first = decide(session, "next", "policy", lambda _: (WAIT,))
    monkeypatch.setattr(time, "time", lambda: 15)
    assert decide(session, "next", "policy", pytest.fail) == first
    if deadline:
        monkeypatch.setattr(time, "time", lambda: 20)
    else:
        observe(session)
    action = STOP if deadline else Action("abstain", "insufficient evidence")
    second = decide(session, "next", "policy", lambda _: (action,))
    assert second.action == action.name
    assert decision_history(session) == (first, second)


def test_fork_preserves_history_and_fences_the_predecessor(journal):
    original = journal.open("old", MANIFEST)
    item = observe(original)
    saved = decide(original, "next", "policy", lambda _: (ASK,))
    changed = replace(MANIFEST, definition="v2")
    new = journal.fork("old", "new", changed, reason="upgrade")
    assert new.previous_observations() == (item,)
    assert new.observations() == decision_history(new) == ()
    assert new.context().reserved == 0
    old = journal.open("old", MANIFEST)
    assert old.context().manifest == saved.context.manifest
    assert old.observations() == (item,)
    assert decision_history(old) == (saved,)
    for session in (original, old):
        with pytest.raises(RuntimeError):
            session.perform("ask", {}, pytest.fail, str, model=True)
    observe(new)
    reopened = journal.fork("old", "new", changed, reason="upgrade")
    assert reopened.observations() == new.observations()
    journal.open("other", MANIFEST)
    for source, manifest, reason in [
        ("old", changed, "different"),
        ("other", changed, "upgrade"),
        ("old", MANIFEST, "upgrade"),
    ]:
        with pytest.raises(ValueError):
            journal.fork(source, "new", manifest, reason=reason)


def test_cannot_fork_a_child_or_missing_run(journal):
    parent = journal.open("p", MANIFEST)
    (key,) = delegate(parent, "g", (CHILD,))
    for source in (key, "unknown"):
        with pytest.raises(ValueError):
            journal.fork(source, "new", MANIFEST, reason="upgrade")
    finish(child_session(parent, key), "done")


def test_uncertain_call_counts_once_across_branches_and_generations(journal):
    manifest = replace(MANIFEST, settings={**DEFAULTS, "max_model_calls": 2})
    old = journal.open("old", manifest)
    send = Mock(side_effect=TimeoutError)
    with pytest.raises(TimeoutError):
        old.perform("lost", {}, send, str, model=True)
    attempt = send.call_args.args[0].attempt
    first = journal.fork("old", "first", manifest, reason="retry elsewhere")
    sibling = journal.fork("old", "second", manifest, reason="alternative")
    first.perform("other", {}, lambda op: OperationResult("ok", {}), str, model=True)
    last = journal.fork("first", "last", manifest, reason="upgrade")
    for run in (last, sibling):
        context = run.context()
        assert context.uncertain == (("old", "lost", attempt),)
        assert (context.used, context.left) == (2, 0)
        with pytest.raises(RuntimeError):
            run.perform("extra", {}, pytest.fail, str, model=True)
    with pytest.raises(RuntimeError):
        journal.open("old", manifest).perform("lost", {}, send, str, model=True, retry=True)
    send.assert_called_once()


def test_rerun_has_its_own_budget_and_cannot_adopt_observations(journal):
    original = journal.open("old", MANIFEST)
    item = observe(original)
    original.perform("ask", {}, lambda op: OperationResult("ok", {}), str, model=True)
    original.complete("ok")
    repeat = original.rerun("again")
    assert repeat.context().used == 0
    assert repeat.previous_observations() == ()
    with pytest.raises(PermissionError):
        repeat.adopt(item.identity)
    repeat.perform("ask", {}, lambda op: OperationResult("ok", {}), str, model=True)
    assert original.context().used == repeat.context().used == 1


@pytest.mark.parametrize("artifact", [False, True])
@pytest.mark.parametrize("same", [False, True])
def test_adoption_checks_declared_dependencies(journal, tmp_path, artifact, same):
    original = journal.open("old", MANIFEST)
    item = observe(original)
    files = Artifacts(tmp_path / "files")
    ref = files.put("old", b"fact")
    manifest = MANIFEST if same else replace(MANIFEST, settings={**DEFAULTS, "model": "new"})
    run = journal.fork("old", "new", manifest, reason="review")

    def adopt(depends):
        if artifact:
            return files.adopt(run, ref, depends)
        return run.adopt(item.identity, depends)

    if not same:
        with pytest.raises(ValueError):
            adopt(None)
        with pytest.raises(ValueError):
            adopt(("model",))
    with pytest.raises(ValueError):
        adopt(("unknown",))
    result = adopt(("definition", "objective", "max_steps"))
    if artifact:
        assert files.read("new", result) == b"fact"
    else:
        assert result == item
        assert run.observations() == (item,)


@pytest.mark.parametrize("artifact", [False, True])
def test_removed_dependency_is_not_equal_to_null(journal, tmp_path, artifact):
    manifest = replace(MANIFEST, settings={**DEFAULTS, "deadline": None})
    old = journal.open("old", manifest)
    item = observe(old)
    files = Artifacts(tmp_path / "files")
    ref = files.put("old", b"fact")
    new = journal.fork("old", "new", MANIFEST, reason="remove setting")
    with pytest.raises(ValueError):
        if artifact:
            files.adopt(new, ref, ("deadline",))
        else:
            new.adopt(item.identity, ("deadline",))


def test_resolution_references_a_saved_decision_and_known_contradictions(journal):
    parent = journal.open("p", MANIFEST)
    (key,) = delegate(parent, "g", (CHILD,))
    child = child_session(parent, key)
    item = observe(child)
    finish(child, "proposal")
    joined = join(parent, "g")
    decision = decide(parent, "review", "policy", lambda _: (STOP,))
    expected = ResolutionResult((key,), (), "best available", decision.location, (item.identity,))
    with pytest.raises(ValueError):
        settle(parent, "bad-decision", joined, lambda _: replace(expected, decision="other"))
    with pytest.raises(ValueError):
        settle(
            parent, "bad-evidence", joined, lambda _: replace(expected, contradictions=("other",))
        )
    assert settle(parent, "final", joined, lambda _: expected) == expected
    assert settle(parent, "final", joined, pytest.fail) == expected


def test_cancellation_returns_only_unsent_child_calls(journal):
    parent = journal.open("p", MANIFEST)
    (key,) = delegate(parent, "g", (CHILD,))
    child = child_session(parent, key)
    child.perform("sent", {}, lambda op: OperationResult("ok", {}), str, model=True)
    decide(child, "next", "policy", lambda _: (ASK,))
    assert parent.context().reserved == 2
    child.cancel()
    assert join(parent, "g").children[0].status == "cancelled"
    assert (parent.context().used, parent.context().reserved) == (1, 0)
    assert parent.context().left == DEFAULTS["max_model_calls"] - 1


def test_waiting_parent_releases_the_only_worker(journal):
    parent = journal.open("p", MANIFEST)
    runner = WorkflowRunner(
        {
            "spawn": Delegate(lambda state: (CHILD,)).tool("spawn"),
            "collect": Join(lambda state, group: group.children[0].output).tool("collect"),
        },
        definition=WorkflowDefinition(
            "v1",
            (Step("spawn", "spawn", "collect"), Step("collect", "collect")),
            "spawn",
            OBJECTIVE,
        ),
        session=parent,
    )
    with ThreadPoolExecutor(1) as pool:
        paused = pool.submit(runner.start, {}).result(timeout=5)
        assert paused.status == "waiting_children"
        (key,) = delegate(parent, paused.state["group"], (CHILD,))
        pool.submit(finish, child_session(parent, key), "answer").result(timeout=5)
        done = pool.submit(runner.resume, "p").result(timeout=5)
    assert (done.status, done.state) == ("completed", "answer")


def test_coordinator_reports_completed_but_unsatisfied(journal):
    control = Control(
        journal, {"flow": Workflow(OBJECTIVE, lambda session, data, execute: None)}, 10
    )
    queued = []
    request = {"run": "p", "request_id": "one", "definition": "flow", "input": {}}
    control.command("/start", request, queued.append)
    control.advance(queued.pop(), pytest.fail)
    status = control.command("/status", {"run": "p"}, pytest.fail)
    assert status["status"] == "completed"
    assert status["acceptance"]["verdict"] == "not_satisfied"
    assert status["acceptance"]["criteria"] == {"has_output": "not_satisfied"}


def test_a_client_replaces_a_paused_run(journal):
    def flow(session, data, execute):
        return session.perform("ask", data, execute, str, model=True)

    def lose(op):
        raise ConnectionError

    control = Control(journal, {"flow": Workflow(OBJECTIVE, flow)}, 10)
    queued = []
    request = {"run": "old", "request_id": "one", "definition": "flow", "input": 1}
    control.command("/start", request, queued.append)
    control.advance(queued.pop(), lose)
    status = control.command("/status", {"run": "old"}, pytest.fail)
    assert (status["status"], status["acceptance"]["verdict"]) == ("paused", "indeterminate")
    assert status["acceptance"]["criteria"] == {"has_output": "indeterminate"}

    link = {"replaces": "old", "reason": "typo", "revision": status["revision"]}
    request = {"run": "new", "request_id": "two", "definition": "flow", "input": 2, **link}
    for revision, error in (None, ValueError), (status["revision"] - 1, RuntimeError):
        with pytest.raises(error, match=r"(?i)revision"):
            control.command("/start", {**request, "revision": revision}, pytest.fail)
    assert control.command("/status", {"run": "old"}, pytest.fail) == status
    control.command("/start", request, queued.append)
    assert control.command("/status", {"run": "old"}, pytest.fail)["status"] == "cancelled"
    (session,) = queued
    assert session.replaces() == ("old", "typo")
    assert session.context().used == 1
    control.advance(session, lambda op: OperationResult(op.inputs, {}))
    assert control.command("/status", {"run": "new"}, pytest.fail)["output"] == "2"


def test_a_step_decides_under_the_objective_of_its_subworkflow(journal):
    seen = []

    def choose(state, key, session):
        def propose(context):
            seen.append(context.objective)
            return (Action("unsafe", "faster"), STOP)

        return decide(session, key, "policy", propose).action

    tool = WorkflowTool("choose", pytest.fail, durable=choose)
    strict = replace(OBJECTIVE, identity="strict", constraints=("safe",))
    leaf = WorkflowDefinition("leaf", (Step("choose", "choose"),), "choose", strict)
    steps = (Step("first", "choose", "nested"), Subworkflow("nested", leaf, "last"))
    definition = WorkflowDefinition(
        "root", (*steps, Step("last", "choose")), "first", MANIFEST.objective
    )
    session = journal.open("p", MANIFEST)
    result = WorkflowRunner({"choose": tool}, definition=definition, session=session).start("")
    assert result.status == "completed"
    assert [record.action for record in decision_history(session)] == ["unsafe", "stop", "unsafe"]
    assert [objective.identity for objective in seen] == ["test-v1", "strict", "test-v1"]
    assert seen[1].parent == "test-v1"


def test_a_failed_nested_change_is_undone_alone(journal):
    session = journal.open("p", MANIFEST)
    # An unpaired surrogate cannot be written as UTF-8 in the decision event.
    broken = replace(ASK, name="ask\ud800")
    invalid = replace(MANIFEST, objective=ObjectiveSpec("bad", {"ok": "missing"}))
    with journal.transaction():
        with pytest.raises(ValueError):
            decide(session, "next", "policy", lambda _: (broken,))
        with pytest.raises(ValueError):
            journal.fork("p", "new", invalid, reason="upgrade")
    assert decision_history(session) == ()
    assert session.context().reserved == 0
    session.complete("still open")


def test_work_needs_the_rules_and_the_saved_objective(journal):
    session = journal.open("p", MANIFEST)
    bare = Journal(journal.path).resume("p", session.revision)
    with pytest.raises(ValueError):
        bare.perform("ask", {}, pytest.fail, str)
    with pytest.raises(ValueError):
        bare.complete("unjudged")

    def flow(session, data, execute):
        return session.perform("ask", data, execute, str)

    queued = []
    request = {"run": "job", "request_id": "one", "definition": "flow", "input": {}}
    Control(journal, {"flow": Workflow(OBJECTIVE, flow)}, 10).command(
        "/start", request, queued.append
    )
    changed = replace(OBJECTIVE, identity="test-v2")
    control = Control(journal, {"flow": Workflow(changed, flow)}, 10)
    send = Mock(return_value=OperationResult("ok", {}))
    control.advance(queued.pop(), send)
    assert control.command("/status", {"run": "job"}, pytest.fail)["status"] == "paused"
    send.assert_not_called()


def test_an_emptied_objective_is_never_satisfied(journal):
    session = journal.open("p", MANIFEST)
    session.objective.criteria.clear()
    with pytest.raises(ValueError):
        session.perform("ask", {}, pytest.fail, str)
    with pytest.raises(ValueError):
        session.complete("ok")
    assert assess(session.objective, "ok", (), RULES).verdict == "indeterminate"


def test_a_reserved_operation_keeps_its_inputs_and_its_deadline(journal, monkeypatch):
    monkeypatch.setattr(time, "time", lambda: 10)
    session = journal.open("p", replace(MANIFEST, settings={**DEFAULTS, "deadline": 20}))
    decide(session, "next", "policy", lambda _: (ASK,))
    with pytest.raises(ValueError):
        session.perform("ask", {"other": True}, pytest.fail, str, model=True)
    with pytest.raises(RuntimeError):
        session.complete("too early")
    monkeypatch.setattr(time, "time", lambda: 20)
    with pytest.raises(RuntimeError):
        session.perform("ask", {}, pytest.fail, str, model=True)
    # A call that can't be sent any more doesn't prevent a partial delivery.
    assert decide(session, "late", "policy", lambda _: (ASK, STOP)).refused == {"ask": "deadline"}
    session.complete("partial")
    assert session.context().reserved == 0


def test_a_reservation_that_appears_during_a_call_keeps_its_inputs(journal, monkeypatch):
    session = journal.open("p", MANIFEST)
    attempt = session._attempt

    def reserve_first(*arguments):
        monkeypatch.setattr(session, "_attempt", attempt)
        decide(session, "next", "policy", lambda _: (ASK,))
        return attempt(*arguments)

    monkeypatch.setattr(session, "_attempt", reserve_first)
    with pytest.raises(ValueError):
        session.perform("ask", {"other": True}, pytest.fail, str, model=True)
    assert session.context().reserved == 1


def test_the_same_decision_taken_twice_is_saved_once(journal):
    session = journal.open("p", MANIFEST)
    barrier = Barrier(2, timeout=5)

    def propose(context):
        barrier.wait()
        return (STOP,)

    with ThreadPoolExecutor(2) as pool:
        records = list(pool.map(lambda _: decide(session, "next", "policy", propose), range(2)))
    assert decision_history(session) == (records[0],) == (records[1],)


def test_used_limits_still_allow_a_stop(journal):
    settings = {**DEFAULTS, "max_steps": 1, "max_model_calls": 2}
    session = journal.open("p", replace(MANIFEST, settings=settings))
    session.perform("ask/0", {}, lambda op: OperationResult("ok", {}), str, model=True)
    saved = decide(session, "next", "policy", lambda _: (ASK, STOP))
    assert (saved.action, saved.refused) == ("stop", {"ask": "steps"})

    small = replace(MANIFEST, settings={**DEFAULTS, "max_model_calls": 0})
    linked = journal.fork("p", "small", small, reason="cheaper")
    assert linked.context().left == 0
    assert decide(linked, "next", "policy", lambda _: (ASK, STOP)).refused == {"ask": "budget"}


def test_only_what_a_child_observed_itself_reaches_its_parent(journal):
    parent = journal.open("p", MANIFEST)
    spec = replace(CHILD, budget=BudgetGrant(0))
    done, cancelled = (child_session(parent, key) for key in delegate(parent, "g", (spec, spec)))
    (key,) = delegate(done, "nested", (spec,))
    grandchild = child_session(done, key)
    hidden = observe(grandchild)
    finish(grandchild, "detail")
    assert done.observations() == (hidden,)
    shared = done.observe("summary", "claim", "supported", source=key)
    item = observe(cancelled)
    cancelled.cancel()
    finish(done, "answer")
    finish(done, "answer")  # A repeated message changes nothing.
    with pytest.raises(RuntimeError):
        finish(done, "another answer")
    joined = join(parent, "g")
    assert joined.observations == (shared.identity, item.identity)
    assert parent.observations() == (shared, item)


def test_a_stale_owner_takes_neither_children_nor_artifacts(journal, tmp_path):
    stale = journal.open("p", MANIFEST)
    (key,) = delegate(stale, "g", (CHILD,))
    parent = journal.open("p", MANIFEST)
    child = child_session(parent, key)
    with pytest.raises(RuntimeError):
        child_session(stale, key)
    finish(child, "answer")

    files = Artifacts(tmp_path / "files")
    ref = files.put("p", b"private")
    old = journal.fork("p", "new", MANIFEST, reason="upgrade")
    new = journal.open("new", MANIFEST)
    with pytest.raises(RuntimeError):
        files.adopt(old, ref)
    with pytest.raises(FileNotFoundError):
        files.read("new", replace(ref, owner="new"))
    copy = files.adopt(new, ref)
    revision = new.revision
    assert files.adopt(new, ref) == copy
    assert new.revision == revision


def test_a_failed_child_reserves_nothing(journal):
    parent = journal.open("p", MANIFEST)
    (key,) = delegate(parent, "g", (CHILD,))
    child = child_session(parent, key)
    decide(child, "next", "policy", lambda _: (ASK,))
    fail(child, "no longer needed")
    assert parent.context().reserved == child.context().reserved == 0


def test_reuse_after_another_input_needs_dependencies(journal):
    control = Control(journal, {"flow": Workflow(OBJECTIVE, lambda *_: "done")}, 10)
    queued, extra = [], {}
    for run in "alice", "bob":
        request = {"run": run, "request_id": run, "definition": "flow", "input": run}
        control.command("/start", {**request, **extra}, queued.append)
        if run == "alice":
            replaced = queued.pop()
            item = observe(replaced)
            extra = {"replaces": "alice", "reason": "typo", "revision": replaced.revision}
    with pytest.raises(ValueError):
        queued[0].adopt(item.identity)
    with pytest.raises(ValueError):
        queued[0].adopt(item.identity, ("input",))
    assert queued[0].adopt(item.identity, ("definition",)) == item


def test_a_nested_objective_is_part_of_the_run(journal):
    tool = WorkflowTool("tool", lambda state, key: state)

    def runner(nested):
        leaf = WorkflowDefinition("leaf", (Step("do", "tool"),), "do", nested)
        root = WorkflowDefinition("root", (Subworkflow("leaf", leaf),), "leaf", OBJECTIVE)
        return WorkflowRunner({"tool": tool}, definition=root, session=journal.open("p", MANIFEST))

    assert runner(OBJECTIVE).start(1).nested["leaf"].verdict == "satisfied"
    assert runner(OBJECTIVE).resume("p").status == "completed"
    with pytest.raises(ValueError):
        runner(replace(OBJECTIVE, diagnostics={"extra": "safe"})).resume("p")


def test_a_call_is_never_sent_inside_a_transaction(journal):
    session = journal.open("p", MANIFEST)
    with journal.transaction(), pytest.raises(RuntimeError):
        session.perform("ask", {}, pytest.fail, str, model=True)
    assert session.context().used == 0


def test_a_linked_run_with_a_larger_limit_leaves_a_reserved_call(journal):
    journal.open("root", MANIFEST)
    small = replace(MANIFEST, settings={**DEFAULTS, "max_model_calls": 1})
    first = journal.fork("root", "first", small, reason="cheaper")
    decide(first, "next", "policy", lambda _: (ASK,))
    second = journal.fork("root", "second", MANIFEST, reason="alternative")
    second.perform("ask", {}, lambda op: OperationResult("ok", {}), str, model=True)
    first.perform("ask", {}, lambda op: OperationResult("ok", {}), str, model=True)
    assert first.context().used == 2
    with pytest.raises(RuntimeError):
        first.perform("again", {}, pytest.fail, str, model=True)


def test_the_last_level_can_still_stop(journal):
    session = journal.open("p", replace(MANIFEST, settings={**DEFAULTS, "max_depth": 0}))
    group = Action("delegate", "review", reserves=Group("g", (CHILD,)))
    saved = decide(session, "next", "policy", lambda _: (group, STOP))
    assert (saved.action, saved.refused) == ("stop", {"delegate": "depth"})


def test_a_recorded_answer_is_saved_once(journal):
    session = journal.open("p", MANIFEST)
    session.record("answer", {"by": "Ada", "agrees": True})
    session.record("answer", {"by": "Ada", "agrees": True})
    with pytest.raises(ValueError):
        session.record("answer", {"by": "Ada", "agrees": 1})
    with pytest.raises(ValueError):
        session.perform("answer", {"by": "Ada", "agrees": True}, pytest.fail, str)
    assert session.observe("answer", "claim", "yes", source="answer").source == "answer"
    session.complete("done")


def test_a_child_does_not_confuse_true_with_one(journal):
    parent = journal.open("p", MANIFEST)
    (key,) = delegate(parent, "g", (CHILD,))
    child = child_session(parent, key)
    finish(child, True)
    finish(child, True)
    with pytest.raises(RuntimeError):
        finish(child, 1)


def test_a_recorded_answer_leaves_the_step_of_a_reserved_call(journal):
    session = journal.open("p", replace(MANIFEST, settings={**DEFAULTS, "max_steps": 1}))
    decide(session, "next", "policy", lambda _: (ASK,))
    with pytest.raises(RuntimeError, match="Step limit"):
        session.record("answer", "yes")
    assert session.perform("ask", {}, lambda op: OperationResult("ok", {}), str, model=True) == "ok"


def test_an_answer_is_not_recorded_without_the_rules(journal, tmp_path):
    journal.open("p", MANIFEST)
    bare = Journal(tmp_path / "runs").resume("p", 0)
    with pytest.raises(ValueError):
        bare.record("answer", "yes")


CALM = replace(MANIFEST, objective=replace(OBJECTIVE, constraints=("calm",)))
WORK = [Intent("ask", {"q": 1}, model=True), Intent("ask", {}), Group("g", (CHILD, CHILD))]


def calm(context, action):
    """Allow work with one spare call, as long as nobody objects."""
    room = context.left >= (2 if isinstance(action.reserves, Group) else 1)
    return not action.reserves or (room and not context.observations)


@pytest.fixture
def strict(tmp_path):
    return Journal(tmp_path / "strict", {**RULES, "calm": calm})


def carry_out(session, work, execute):
    """Start the work that a decision reserved."""
    if isinstance(work, Intent):
        return session.perform(work.location, work.inputs, execute, str, model=work.model)
    return schedule(session, work.name, work.specs, lambda child: execute(None).raw)


@pytest.mark.parametrize("work", WORK)
def test_decided_work_does_not_start_once_a_constraint_refuses_it(strict, work):
    session = strict.open("p", CALM)
    act = Action("act", "calm so far", reserves=work)
    first = decide(session, "next", "policy", lambda _: (act,))
    reserved = session.context().reserved
    observe(session)
    for _ in range(2):  # The refusal leaves the reservation until the run decides again.
        with pytest.raises(StaleDecisionError, match="next: calm now refuses act"):
            carry_out(session, work, pytest.fail)
    if isinstance(work, Group):
        with pytest.raises(StaleDecisionError):
            child_session(session, first.reserved[0])
    assert session.context().reserved == reserved

    second = decide(session, "next", "policy", lambda _: (act, STOP))
    assert (second.action, second.refused) == ("stop", {"act": "calm"})
    assert decision_history(session) == (first, second)
    assert decide(session, "next", "policy", pytest.fail) == second
    assert (session.context().used, session.context().reserved) == (0, 0)
    if isinstance(work, Group):
        assert {child.status for child in join(session, "g").children} == {"cancelled"}
    session.complete("done")


@pytest.mark.parametrize("work", WORK)
def test_decided_work_starts_if_the_constraints_still_allow_it(strict, work):
    # Its own reservation leaves too few calls for the constraint, which must not count it.
    calls = {"max_model_calls": 5 if isinstance(work, Group) else 1}
    session = strict.open("p", replace(CALM, settings={**DEFAULTS, **calls}))
    decide(session, "next", "policy", lambda _: (Action("act", "calm", reserves=work),))
    assert carry_out(session, work, lambda op: OperationResult("done", {}))


def test_a_call_does_not_outlive_its_withdrawn_decision(strict, monkeypatch):
    """The run decides again between the moment a call is prepared and the moment it is sent."""
    session = strict.open("p", CALM)
    decide(session, "next", "policy", lambda _: (ASK,))
    attempt = session._attempt

    def withdraw_first(*arguments):
        monkeypatch.setattr(session, "_attempt", attempt)
        observe(session)
        assert decide(session, "next", "policy", lambda _: (ASK, STOP)).action == "stop"
        return attempt(*arguments)

    monkeypatch.setattr(session, "_attempt", withdraw_first)
    for _ in range(2):
        with pytest.raises(StaleDecisionError, match="withdrawn"):
            session.perform("ask", {}, pytest.fail, str, model=True)
    assert (session.context().used, session.context().reserved) == (0, 0)


def test_the_second_check_sees_the_objective_that_was_declared(tmp_path):
    def declares_it(context, action):
        specs = action.reserves.specs if action.reserves else ()
        return not context.observations or all(s.objective.constraints for s in specs)

    session = Journal(tmp_path / "db", {**RULES, "calm": declares_it}).open("p", CALM)
    act = Action("act", "calm", reserves=Group("g", (CHILD,)))
    decide(session, "next", "policy", lambda _: (act,))
    observe(session)
    assert not declares_it(session.context(), act)
    with pytest.raises(StaleDecisionError):
        schedule(session, "g", (CHILD,), pytest.fail)


def test_a_group_that_started_is_not_refused_half_way(strict):
    session = strict.open("p", CALM)
    group = Group("g", (CHILD, CHILD))
    first = decide(session, "next", "policy", lambda _: (Action("act", "calm", reserves=group),))
    observe_child = child_session(session, first.reserved[0])
    observe(observe_child)
    finish(observe_child, "answer")
    assert session.observations()
    assert decide(session, "next", "policy", pytest.fail) == first
    finish(child_session(session, first.reserved[1]), "answer")
    assert len(join(session, "g").children) == 2


def test_a_withdrawal_survives_an_interruption(strict, monkeypatch):
    session = strict.open("p", CALM)
    act = Action("act", "calm so far", reserves=WORK[0])
    first = decide(session, "next", "policy", lambda _: (act,))
    observe(session)
    with pytest.raises(KeyboardInterrupt):
        decide(session, "next", "policy", Mock(side_effect=KeyboardInterrupt))
    assert session.context().reserved == 0
    resumed = strict.open("p", CALM)
    second = decide(resumed, "next", "policy", lambda _: (STOP,))
    assert decision_history(resumed) == (first, second)


def test_a_repetition_takes_inputs_but_no_reply_of_a_model(journal, tmp_path):
    files, run = Artifacts(tmp_path / "files"), journal.open("p", MANIFEST)
    (key,) = delegate(run, "g", (CHILD,))
    child = child_session(run, key)
    given, drawn = files.put(key, b"extract"), files.put(key, b"drawing")
    child.perform("read", {}, lambda op: OperationResult(asdict(given), {}), dict)
    refused = files.put(key, b"refused")
    replies = iter([asdict(refused), asdict(drawn)])

    def draw(**options):
        def check(raw):
            if raw == asdict(refused):
                raise ValueError("Draw it again")
            return raw

        ask = lambda op: OperationResult(next(replies), {})  # noqa: E731
        return child.perform("draw", {}, ask, check, model=True, **options)

    with pytest.raises(ValueError, match="again"):
        draw()
    draw(retry=True)
    finish(child, "answer")
    run.complete("done")
    linked = journal.fork("p", "linked", MANIFEST, reason="review")
    repeat = run.rerun("repeat")
    for new in linked, repeat:
        assert files.read(new.key, files.adopt(new, given)) == b"extract"
    assert files.read("linked", files.adopt(linked, drawn)) == b"drawing"
    for reply in refused, drawn:
        with pytest.raises(PermissionError, match="repetition"):
            files.adopt(repeat, reply)
    with pytest.raises(PermissionError, match="belong"):
        files.adopt(repeat, files.put("other", b"private"))

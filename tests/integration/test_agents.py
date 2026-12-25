"""Failures, cancellation, resolution and audited changes in a group of children."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier
from time import sleep

import pytest

from aware import (
    BudgetGrant,
    ChildFailedError,
    Delegate,
    DelegationSpec,
    ExecutionManifest,
    Join,
    Journal,
    OperationPendingError,
    OperationResult,
    ResolutionResult,
    Step,
    WorkflowDefinition,
    WorkflowRunner,
    child_session,
    delegate,
    finish,
    join,
    schedule,
    settle,
)
from aware.config import resolve
from aware.control import Control
from tests.objectives import OBJECTIVE, RULES

SPECS = tuple(DelegationSpec("task-v1", i, ("model",), BudgetGrant(2), OBJECTIVE) for i in range(2))


def start(tmp_path, **options):
    journal = Journal(tmp_path / "operations.sqlite3", RULES)
    manifest = ExecutionManifest("v1", *resolve(options, {}, None), OBJECTIVE)
    return journal, manifest, journal.open("p", manifest)


def reply(value):
    return lambda op: OperationResult(value, {})


def test_a_failed_child_reports_why_and_returns_unused_calls(tmp_path):
    _, _, parent = start(tmp_path, max_model_calls=4)

    def lose(op):
        raise TimeoutError

    def run(child):
        if child.settings["context"] == 1:
            return child.perform("ask", {}, reply("yes"), str, model=True)
        with pytest.raises(TimeoutError):
            child.perform("ask", {}, lose, str, model=True)
        raise ChildFailedError("no source found")

    first, second = schedule(parent, "g", SPECS, run).children
    assert (first.status, first.output, first.diagnostic) == ("failed", None, "no source found")
    assert (second.status, second.output) == ("completed", "yes")
    # The lost call stays charged, so two of the four calls are left.
    extra = (DelegationSpec("task-v1", 2, ("model",), BudgetGrant(3), OBJECTIVE),)
    with pytest.raises(RuntimeError, match="grant"):
        delegate(parent, "more", extra)
    delegate(parent, "more", (DelegationSpec("task-v1", 2, ("model",), BudgetGrant(2), OBJECTIVE),))


def test_a_cancelled_child_does_not_block_its_parent(tmp_path):
    _, _, parent = start(tmp_path)
    keys = delegate(parent, "g", SPECS)
    child_session(parent, keys[0]).cancel()
    assert join(parent, "g") is None
    children = schedule(parent, "g", SPECS, lambda child: "done").children
    assert [child.status for child in children] == ["cancelled", "completed"]
    parent.complete("done")


def test_a_resolution_covers_every_proposal(tmp_path):
    _, _, parent = start(tmp_path)

    def run(child):
        if child.settings["context"] == 1:
            raise ChildFailedError("empty")
        return "proposal"

    joined = schedule(parent, "g", SPECS, run)
    good, bad = (child.run_id for child in joined.children)
    dispute = {"run_id": bad, "evidence": "empty"}
    for location, invalid in {
        "missing": ResolutionResult((good,), (), "why"),
        "failed": ResolutionResult((good, bad), (), "why"),
        "silent": ResolutionResult((good,), (dispute,), " "),
        "unproven": ResolutionResult((good,), ({"run_id": bad},), "why"),
        "blank": ResolutionResult((good,), ({**dispute, "evidence": ""},), "why"),
    }.items():
        with pytest.raises(ValueError, match="proposal"):
            settle(parent, location, joined, lambda _, result=invalid: result)
    expected = ResolutionResult((good,), (dispute,), "Only one proposal.")
    assert settle(parent, "final", joined, lambda _: expected) == expected
    assert settle(parent, "final", joined, lambda _: pytest.fail()) == expected


def test_a_resolution_can_wait_for_the_application(tmp_path):
    journal, manifest, parent = start(tmp_path, uncertain_policy="retry")
    joined = schedule(parent, "g", SPECS, lambda child: child.settings["context"])
    asked = []

    def ask(group):
        asked.append(group)

    for _ in range(4):
        with pytest.raises(OperationPendingError):
            settle(journal.open("p", manifest), "decide", joined, ask)
    assert len(asked) == 1
    with journal.transaction() as db:
        (attempt,) = db.execute("select attempt from operations where location='decide'").fetchone()
    keys = [child.run_id for child in joined.children]
    decision = {"retained": keys, "disputed": [], "justification": "Both hold."}
    parent = journal.open("p", manifest)
    parent.reconcile("decide", attempt, OperationResult(decision, {}), "form 12")
    assert settle(parent, "decide", joined, ask).retained == tuple(keys)


def test_a_change_of_policy_reaches_unfinished_children(tmp_path):
    journal, manifest, parent = start(tmp_path, max_attempts=1)

    def lose(op):
        raise TimeoutError

    def run(child, execute):
        return child.perform("ask", child.settings["context"], execute, str, model=True)

    def flaky(op):
        return lose(op) if op.inputs else OperationResult("first", {})

    with pytest.raises(TimeoutError):
        schedule(parent, "g", SPECS, lambda child: run(child, flaky))
    parent = journal.open("p", manifest)
    parent.retry_pending = True
    with pytest.raises(RuntimeError, match="Attempt limit"):
        schedule(parent, "g", SPECS, lambda child: run(child, reply("second")))
    parent.configure({"max_attempts": 2, "max_model_calls": 40}, reason="provider outage")
    # The original manifest still opens the run, with the new limits.
    parent = journal.open("p", manifest)
    assert (parent.settings["max_attempts"], parent.settings["max_model_calls"]) == (2, 40)
    parent.retry_pending = True
    children = schedule(parent, "g", SPECS, lambda child: run(child, reply("second"))).children
    assert [child.output for child in children] == ["first", "second"]
    with journal.transaction() as db:
        assert db.execute("select count(*) from policy_changes").fetchone() == (2,)
    other = ExecutionManifest("v1", *resolve({"max_attempts": 9}, {}, None), OBJECTIVE)
    with pytest.raises(ValueError, match="manifest"):
        journal.open("p", other)


def test_a_resumed_delegation_compares_json_values(tmp_path):
    _, _, parent = start(tmp_path)
    delegate(parent, "g", (DelegationSpec("task-v1", True, ("model",), BudgetGrant(1), OBJECTIVE),))
    with pytest.raises(ValueError, match="Delegation changed"):
        delegate(
            parent, "g", (DelegationSpec("task-v1", 1, ("model",), BudgetGrant(1), OBJECTIVE),)
        )


def test_an_output_must_respect_its_contract(tmp_path):
    _, _, parent = start(tmp_path)
    spec = DelegationSpec("task-v1", 0, ("local",), BudgetGrant(0), OBJECTIVE, "positive-v1")
    outputs = [-1, 1]

    def positive(value):
        if value <= 0:
            raise ValueError("Expected a positive number")
        return value

    with pytest.raises(ValueError, match="Unregistered output contract: positive-v1"):
        schedule(parent, "g", (spec,), lambda child: pytest.fail())
    contracts = {"positive-v1": positive}
    with pytest.raises(ValueError, match="Expected a positive number"):
        schedule(parent, "g", (spec,), lambda child: outputs.pop(0), contracts)
    assert join(parent, "g") is None
    (child,) = schedule(parent, "g", (spec,), lambda child: outputs.pop(0), contracts).children
    assert (child.status, child.output) == ("completed", 1)


@pytest.mark.parametrize("granted", ["model", "local"])
def test_a_child_uses_only_its_capabilities(tmp_path, granted):
    _, _, parent = start(tmp_path)
    (key,) = delegate(parent, "g", (DelegationSpec("t", 0, (granted,), BudgetGrant(1), OBJECTIVE),))
    child = child_session(parent, key)
    assert child.perform("allowed", {}, reply(1), int, model=granted == "model") == 1
    with pytest.raises(PermissionError, match="Missing capability"):
        child.perform("refused", {}, lambda op: pytest.fail(), int, model=granted != "model")


def test_a_closed_child_has_no_pending_operation(tmp_path):
    journal, _, parent = start(tmp_path)

    def lose(op):
        raise TimeoutError

    def run(child):
        with pytest.raises(TimeoutError):
            child.perform("ask", {}, lose, str, model=True)
        if child.settings["context"] == 0:
            raise ChildFailedError("lost")
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        schedule(parent, "g", SPECS, run)
    with journal.transaction() as db:
        db.execute("insert into controls values('p','{}','interrupted')")
        pending = Control(journal, {}, 5).status(db, "p")["pending"]
    # Only the child that is still open can be reconciled.
    assert [item["run"] for item in pending] == [delegate(parent, "g", SPECS)[1]]


def test_a_child_receives_nothing_that_was_not_transmitted(tmp_path):
    journal, manifest, _ = start(tmp_path)
    private = {**manifest.settings, "private_note": "for the parent", "deadline": 4e9}
    parent = journal.open("q", replace(manifest, settings=private))
    seen = []

    def run(child):
        seen.append(child.settings)
        grandchild = (DelegationSpec("leaf-v1", "leaf", ("model",), BudgetGrant(0), OBJECTIVE),)
        schedule(child, "nested", grandchild, lambda leaf: seen.append(leaf.settings))

    schedule(parent, "g", SPECS, run)
    assert [settings["context"] for settings in seen] == [0, "leaf", 1, "leaf"]
    for settings in seen:
        assert "private_note" not in settings
        assert settings["deadline"] == 4e9
        assert settings["timeout"] == manifest.settings["timeout"]


def test_each_target_has_its_function(tmp_path):
    journal, _, parent = start(tmp_path)
    specs = SPECS[0], replace(SPECS[1], target="critic-v1")
    roles = {"task-v1": lambda child: "task", "critic-v1": lambda child: "critic"}
    with pytest.raises(ValueError, match="critic-v1"):
        schedule(parent, "g", specs, {"task-v1": pytest.fail})
    with journal.transaction() as db:
        assert db.execute("select count(*) from links").fetchone() == (0,)
    joined = schedule(parent, "g", specs, roles)
    assert [child.output for child in joined.children] == ["task", "critic"]
    assert schedule(parent, "g", specs, dict.fromkeys(roles, pytest.fail)) == joined


def test_children_that_delegate_together_never_exceed_the_grant(tmp_path):
    """Two children compete, and each result that returns calls is published twice."""
    _, _, parent = start(tmp_path, max_model_calls=4, parallelism=2)
    together = Barrier(2, timeout=5)

    def ask(run, name):
        return run.perform(name, {}, reply("ok"), str, model=True)

    def work(child):
        together.wait()
        with pytest.raises(RuntimeError, match="Insufficient grant"):
            delegate(child, "large", (replace(SPECS[0], budget=BudgetGrant(3)),))
        (key,) = delegate(child, "small", (SPECS[0],))
        with pytest.raises(RuntimeError, match="Model call limit"):
            ask(child, "reserved")
        nested = child_session(child, key)
        ask(nested, "used")
        together.wait()
        for _ in range(2):
            finish(nested, "done")
        ask(child, "returned")
        with pytest.raises(RuntimeError, match="Model call limit"):
            ask(child, "exhausted")
        return "done"

    with pytest.raises(RuntimeError, match="Insufficient grant"):
        delegate(parent, "g", (*SPECS, SPECS[0]))
    schedule(parent, "g", SPECS, work)
    assert parent.usage()["calls"] == 4
    assert (parent.context().used, parent.context().left) == (4, 0)


def test_a_transaction_reads_an_objective_while_another_session_waits(tmp_path):
    journal, _, parent = start(tmp_path)
    first, second = (child_session(parent, key) for key in delegate(parent, "g", SPECS))
    with ThreadPoolExecutor(1) as pool:
        with journal.transaction():
            waiting = pool.submit(lambda: second.objective)
            sleep(0.2)  # Without it, the test could pass by luck, but never fail.
            assert first.objective == OBJECTIVE.within(parent.objective)
        assert waiting.result() == first.objective


def test_one_worker_process_serves_a_group_whose_parent_waits(tmp_path):
    from aware.service import local_worker
    from examples.theorem_agent.model import Placeholder

    journal, manifest, _ = start(tmp_path)
    messages = [{}, {"content": json.dumps({"theorem": "x"})}]
    received = []

    def runner():
        steps = Step("spawn", "spawn", "collect"), Step("collect", "collect")
        return WorkflowRunner(
            {
                "spawn": Delegate(lambda state: SPECS).tool("spawn"),
                "collect": Join(
                    lambda state, group: received.append(group) or len(group.children)
                ).tool("collect"),
            },
            definition=WorkflowDefinition("v1", steps, "spawn", OBJECTIVE),
            session=journal.open("p", manifest),
        )

    parent = runner()
    assert parent.start({}).status == "waiting_children"
    with journal.transaction() as db:
        keys = [row[0] for row in db.execute("select child from links order by position")]
    children = [child_session(parent.session, key) for key in keys]
    with local_worker(Placeholder(), 30, 1, journal=journal) as execute:

        def work(child):
            job = {"model": "m", "messages": messages}
            output = child.perform("ask", job, execute, lambda raw: raw["choices"][0], model=True)
            finish(child, output["message"]["content"])

        with ThreadPoolExecutor(2) as pool:
            list(pool.map(work, children))
    for _ in range(2):
        done = runner().resume("p")
        assert (done.status, done.state) == ("completed", 2)
    (group,) = received
    assert [(child.run_id, child.output) for child in group.children] == [
        (key, '{"search": "x"}') for key in keys
    ]
    with journal.transaction() as db:
        assert db.execute("select count(*),count(raw) from attempts where run<>'p'").fetchone() == (
            2,
            2,
        )

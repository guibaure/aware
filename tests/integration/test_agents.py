"""Failures, cancellation, resolution and audited changes in a group of children."""

from dataclasses import replace

import pytest

from aware import (
    BudgetGrant,
    ChildFailedError,
    DelegationSpec,
    ExecutionManifest,
    Journal,
    OperationPendingError,
    OperationResult,
    ResolutionResult,
    child_session,
    delegate,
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

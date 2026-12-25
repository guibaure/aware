import hashlib
import json

import pytest

from aware import (
    ActionPolicy,
    Branch,
    SQLiteRunStore,
    Step,
    Subworkflow,
    WorkflowDefinition,
    WorkflowRunner,
    WorkflowTool,
)
from tests.objectives import OBJECTIVE, RULES


def _runner(tmp_path, definition, *, tools=None, **kwargs):
    return WorkflowRunner(
        tools or {"increment": WorkflowTool("increment", lambda state, key: state + 1)},
        SQLiteRunStore(tmp_path / "runs.sqlite3"),
        definition=definition,
        **kwargs,
        rules=RULES,
    )


@pytest.mark.parametrize("initial,expected,target", [(0, 1, "once"), (1, 3, "twice")])
def test_branch_selects_only_its_declared_path(tmp_path, initial, expected, target):
    definition = WorkflowDefinition(
        "branch",
        (
            Branch("choose", lambda state: "once" if state == 0 else "twice", ("once", "twice")),
            Step("once", "increment"),
            Step("twice", "increment", "once"),
        ),
        "choose",
        OBJECTIVE,
    )
    result = _runner(tmp_path, definition).start(initial)
    assert (result.status, result.state) == ("completed", expected)
    assert result.trace[0] == {"step_count": 1, "tool": "choose", "outcome": f'branch:"{target}"'}


def test_terminating_loop_shares_budget_with_tools_and_subworkflow(tmp_path):
    body = WorkflowDefinition("body", (Step("increment", "increment"),), "increment", OBJECTIVE)
    definition = WorkflowDefinition(
        "loop",
        (
            Branch("again", lambda state: "body" if state < 2 else None, ("body",)),
            Subworkflow("body", body, "again"),
        ),
        "again",
        OBJECTIVE,
    )
    limited = _runner(tmp_path, definition, max_steps=4).start(0)
    assert (limited.status, limited.state, limited.step_count) == ("limit_reached", 2, 4)
    done = _runner(tmp_path, definition, max_steps=5).start(0)
    assert (done.status, done.state, done.step_count) == ("completed", 2, 5)


def test_branch_only_cycle_is_bounded(tmp_path):
    definition = WorkflowDefinition(
        "cycle",
        (
            Branch("first", lambda state: "second", ("second",)),
            Branch("second", lambda state: "first", ("first",)),
        ),
        "first",
        OBJECTIVE,
    )
    result = _runner(tmp_path, definition, max_steps=3).start(7)
    assert (result.status, result.state, result.step_count) == ("limit_reached", 7, 3)
    assert [event["tool"] for event in result.trace] == ["first", "second", "first"]


def test_nested_reuse_has_distinct_names_and_connects_branch_exits(tmp_path):
    leaf = WorkflowDefinition(
        "leaf",
        (
            Step("increment", "increment", "exit"),
            Branch("exit", lambda state: None, ()),
        ),
        "increment",
        OBJECTIVE,
    )
    nested = WorkflowDefinition("nested", (Subworkflow("review", leaf),), "review", OBJECTIVE)
    definition = WorkflowDefinition(
        "twice",
        (
            Subworkflow("first", nested, "second"),
            Subworkflow("second", nested, "last"),
            Step("last", "increment"),
        ),
        "first",
        OBJECTIVE,
    )
    result = _runner(tmp_path, definition, max_steps=5).start(0)
    assert (result.status, result.state, result.step_count) == ("completed", 3, 5)
    decisions = [event for event in result.trace if event["outcome"].startswith("branch:")]
    assert [event["tool"] for event in decisions] == ["first/review/exit", "second/review/exit"]
    assert [json.loads(event["outcome"][7:]) for event in decisions] == [
        "second/review/increment",
        "last",
    ]


@pytest.mark.parametrize("choice", ["undeclared", 12, ["tool"]])
def test_undeclared_selection_fails_before_any_tool(tmp_path, choice):
    calls = []
    definition = WorkflowDefinition(
        "invalid-choice",
        (
            Branch("choose", lambda state: choice, ("tool",)),
            Step("tool", "record"),
        ),
        "choose",
        OBJECTIVE,
    )
    result = _runner(
        tmp_path,
        definition,
        tools={"record": WorkflowTool("record", lambda state, key: calls.append(key))},
    ).start({"private": "not-in-trace"})
    assert (result.status, result.step_count) == ("failed", 1)
    assert calls == []
    assert "not-in-trace" not in str(result.trace)


def test_selector_exception_fails_without_advancing(tmp_path):
    def choose(state):
        raise ValueError("selector failed")

    definition = WorkflowDefinition(
        "exception", (Branch("choose", choose, ()),), "choose", OBJECTIVE
    )
    result = _runner(tmp_path, definition).start(0)
    assert (result.status, result.step_count) == ("failed", 1)
    assert "selector failed" in result.error


def test_invalid_graphs_are_rejected_before_start(tmp_path):
    with pytest.raises(ValueError, match="invalid transition"):
        WorkflowDefinition(
            "missing",
            (Branch("choose", lambda state: "missing", ("missing",)),),
            "choose",
            OBJECTIVE,
        )
    with pytest.raises(ValueError, match="unique steps"):
        WorkflowDefinition(
            "duplicate", (Step("one", "increment"), Step("one", "increment")), "one", OBJECTIVE
        )
    with pytest.raises(ValueError, match="unknown declarative tool"):
        _runner(
            tmp_path, WorkflowDefinition("unknown", (Step("one", "unknown"),), "one", OBJECTIVE)
        )
    child = WorkflowDefinition("child", (Step("step", "increment"),), "step", OBJECTIVE)
    with pytest.raises(ValueError, match="collision"):
        _runner(
            tmp_path,
            WorkflowDefinition(
                "collision",
                (
                    Subworkflow("child", child),
                    Step("child/step", "increment"),
                ),
                "child",
                OBJECTIVE,
            ),
        )
    recursive = WorkflowDefinition("recursive", (Step("one", "increment"),), "one", OBJECTIVE)
    object.__setattr__(recursive, "steps", (Subworkflow("one", recursive),))
    with pytest.raises(ValueError, match="recursive subworkflow"):
        _runner(tmp_path, recursive)
    with pytest.raises(KeyError, match="unknown run"):
        SQLiteRunStore(tmp_path / "runs.sqlite3").load("never-started")


def _effect_definition():
    child = WorkflowDefinition("child", (Step("send", "send"),), "send", OBJECTIVE)
    return WorkflowDefinition(
        "effect",
        (
            Branch("choose", lambda state: "review", ("review",)),
            Subworkflow("review", child, "finish"),
            Step("finish", "increment"),
        ),
        "choose",
        OBJECTIVE,
    )


@pytest.mark.parametrize("approved", [True, False])
def test_approval_inside_subworkflow_survives_restart(tmp_path, approved):
    calls = []
    tools = {
        "send": WorkflowTool("send", lambda state, key: calls.append(key) or state + 1, True),
        "increment": WorkflowTool("increment", lambda state, key: state + 1),
    }
    definition = _effect_definition()
    pending = _runner(
        tmp_path, definition, tools=tools, policies={"send": ActionPolicy.APPROVAL}
    ).start(0)
    store = SQLiteRunStore(tmp_path / "runs.sqlite3")
    assert store.load(pending.run_id)["next_step"] == "review/send"
    assert pending.status == "awaiting_approval"
    restarted = _runner(tmp_path, definition, tools=tools, policies={"send": ActionPolicy.APPROVAL})
    assert restarted.resume(pending.run_id).status == "awaiting_approval"
    assert calls == []
    result = restarted.resume(pending.run_id, approve=approved)
    if approved:
        assert (result.status, result.state, result.step_count) == ("completed", 2, 3)
        assert calls == [hashlib.sha256(f"{pending.run_id}:1:send".encode()).hexdigest()]
    else:
        assert (result.status, result.state, result.step_count) == ("rejected", 0, 1)
        assert calls == []


def test_forbidden_effect_inside_subworkflow_is_not_called(tmp_path):
    calls = []
    result = _runner(
        tmp_path,
        _effect_definition(),
        tools={
            "send": WorkflowTool("send", lambda state, key: calls.append(key), True),
            "increment": WorkflowTool("increment", lambda state, key: state + 1),
        },
    ).start(0)
    assert result.status == "forbidden"
    assert calls == []


@pytest.mark.parametrize("resolution", ["retry", "completed"])
def test_interrupted_effect_inside_subworkflow_requires_resolution(tmp_path, resolution):
    calls = []

    def send(state, key):
        calls.append(key)
        if len(calls) == 1:
            raise KeyboardInterrupt
        return state + 1

    tools = {
        "send": WorkflowTool("send", send, True),
        "increment": WorkflowTool("increment", lambda state, key: state + 1),
    }
    definition = _effect_definition()
    runner = _runner(tmp_path, definition, tools=tools, policies={"send": ActionPolicy.AUTOMATIC})
    with pytest.raises(KeyboardInterrupt):
        runner.start(0, run_id="interrupted")
    restarted = _runner(
        tmp_path, definition, tools=tools, policies={"send": ActionPolicy.AUTOMATIC}
    )
    assert restarted.resume("interrupted").status == "uncertain"
    assert len(calls) == 1
    result = restarted.resume("interrupted", resolution=resolution, completed_state=1)
    assert (result.status, result.state, result.step_count) == ("completed", 2, 3)
    assert len(calls) == (2 if resolution == "retry" else 1)
    assert set(calls) == {hashlib.sha256(b"interrupted:1:send").hexdigest()}


def test_restart_after_branch_checkpoint_keeps_the_chosen_path(tmp_path):
    path = tmp_path / "runs.sqlite3"
    selections = []

    def choose(state):
        selections.append(state)
        return "increment"

    class InterruptedStore(SQLiteRunStore):
        def save(self, row, *, event=None):
            super().save(row, event=event)
            if event and event[1].startswith("branch:"):
                raise KeyboardInterrupt

    definition = WorkflowDefinition(
        "persist-choice",
        (
            Branch("choose", choose, ("increment",)),
            Step("increment", "increment"),
        ),
        "choose",
        OBJECTIVE,
    )
    tools = {"increment": WorkflowTool("increment", lambda state, key: state + 1)}
    first = WorkflowRunner(tools, InterruptedStore(path), definition=definition, rules=RULES)
    with pytest.raises(KeyboardInterrupt):
        first.start(0, run_id="persisted")
    restarted = WorkflowRunner(tools, SQLiteRunStore(path), definition=definition, rules=RULES)
    result = restarted.resume("persisted")
    assert (result.status, result.state, result.step_count) == ("completed", 1, 2)
    assert selections == [0]

from dataclasses import replace
from types import SimpleNamespace

import pytest

from aware import (
    Branch,
    ObjectiveSpec,
    SQLiteRunStore,
    Step,
    Subworkflow,
    WorkflowDefinition,
    WorkflowRunner,
    WorkflowTool,
    assess,
)
from tests.objectives import OBJECTIVE, RULES


@pytest.mark.parametrize(
    "changes",
    [
        {"criteria": {}, "diagnostics": {"helpful": "check"}},
        {"criteria": {" ": "check"}},
        {"diagnostics": {"has_output": "check"}},
        {"constraints": ("",)},
        {"preferences": (" ",)},
        {"parent": ""},
    ],
)
def test_invalid_objective(changes):
    with pytest.raises(ValueError):
        replace(OBJECTIVE, **changes)


@pytest.mark.parametrize(
    "changes",
    [
        {"criteria": {"ok": "unknown"}},
        {"diagnostics": {"extra": "unknown"}},
        {"constraints": ("unknown",)},
        {"preferences": ("unknown",)},
    ],
)
def test_every_rule_must_be_registered(changes):
    with pytest.raises(ValueError):
        replace(OBJECTIVE, **changes).require(RULES)


def workflow(objective):
    return WorkflowDefinition("work", (Step("do", "tool"),), "do", objective)


@pytest.mark.parametrize("kind", ["workflow", "subworkflow", "driver"])
@pytest.mark.parametrize("invalid", ["unknown", "empty"])
def test_invalid_objective_prevents_start(tmp_path, kind, invalid):
    bad = ObjectiveSpec("bad", {"ok": "missing"})
    options = {"definition": workflow(bad)}
    if kind == "subworkflow":
        steps = (Step("first", "tool", "next"), Subworkflow("next", workflow(bad)))
        options = {"definition": WorkflowDefinition("root", steps, "first", OBJECTIVE)}
    if kind == "driver":
        options = {"driver": SimpleNamespace(identity="agent", objective=bad, choose=pytest.fail)}
    tools = {"tool": WorkflowTool("tool", pytest.fail)}
    with pytest.raises((TypeError, ValueError)):
        if invalid == "empty":
            # A frozen objective must keep its last mandatory criterion or fail validation.
            del bad.criteria["ok"]
        WorkflowRunner(tools, SQLiteRunStore(tmp_path / "runs"), rules=RULES, **options)


def test_a_failed_requirement_outweighs_missing_evidence():
    objective = ObjectiveSpec("both", {"first": "no", "second": "unknown"})
    rules = {"no": lambda *_: False, "unknown": lambda *_: None}
    assert assess(objective, {}, (), rules).verdict == "not_satisfied"


@pytest.mark.parametrize(
    ("value", "verdict"),
    [
        (True, "satisfied"),
        (False, "not_satisfied"),
        (None, "indeterminate"),
        (1, "indeterminate"),
        (RuntimeError(), "indeterminate"),
    ],
)
def test_completion_and_acceptance_are_independent(tmp_path, value, verdict):
    def check(output, observations):
        if isinstance(value, Exception):
            raise value
        return value

    objective = ObjectiveSpec("review", {"valid": "check"}, diagnostics={"fast": "slow"})
    result = WorkflowRunner(
        {"tool": WorkflowTool("tool", lambda state, key: state + 1)},
        SQLiteRunStore(tmp_path / "runs"),
        definition=workflow(objective),
        rules={"check": check, "slow": lambda *_: False},
    ).start(0)
    assert (result.status, result.state) == ("completed", 1)
    assert result.acceptance.verdict == verdict
    assert result.acceptance.criteria == {"valid": verdict}
    assert result.acceptance.diagnostics == {"fast": "not_satisfied"}
    errors = {"valid"} if isinstance(value, Exception) or type(value) is int else set()
    assert set(result.acceptance.errors) == errors


def test_only_the_visited_subworkflow_is_judged(tmp_path):
    leaf = workflow(ObjectiveSpec("review", {"positive": "positive"}))
    steps = (
        Branch("choose", lambda state: "right", ("left", "right")),
        Subworkflow("left", leaf),
        Subworkflow("right", leaf),
    )
    runner = WorkflowRunner(
        {"tool": WorkflowTool("tool", lambda state, key: -1)},
        SQLiteRunStore(tmp_path / "runs"),
        definition=WorkflowDefinition("root", steps, "choose", OBJECTIVE),
        rules={**RULES, "positive": lambda output, observations: output > 0},
    )
    result = runner.start(1)
    assert result.acceptance.verdict == "satisfied"
    assert result.nested["left"].verdict == "indeterminate"
    assert result.nested["right"].verdict == "not_satisfied"


def test_unfinished_work_is_not_judged_on_intermediate_state(tmp_path):
    steps = (Step("first", "tool", "last"), Step("last", "tool"))
    result = WorkflowRunner(
        {"tool": WorkflowTool("tool", lambda state, key: state + 1)},
        SQLiteRunStore(tmp_path / "runs"),
        definition=WorkflowDefinition("root", steps, "first", OBJECTIVE),
        rules=RULES,
        max_steps=1,
    ).start(0)
    assert result.status == "limit_reached"
    assert result.acceptance.criteria == {"has_output": "indeterminate"}
    assert result.acceptance.verdict == "indeterminate"

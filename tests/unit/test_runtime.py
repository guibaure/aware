import pytest

from aware import (
    ActionPolicy,
    SQLiteRunStore,
    Step,
    WorkflowDefinition,
    WorkflowRunner,
    WorkflowTool,
)
from tests.objectives import OBJECTIVE, RULES


def _definition():
    return WorkflowDefinition(
        "twice",
        (Step("first", "increment", "second"), Step("second", "increment")),
        "first",
        OBJECTIVE,
    )


def test_fixed_workflow_persists_transitions_and_trace(tmp_path):
    store = SQLiteRunStore(tmp_path / "runs.sqlite3")
    tool = WorkflowTool("increment", lambda state, key: state + 1)
    result = WorkflowRunner(
        {"increment": tool}, store, definition=_definition(), rules=RULES
    ).start(0)
    assert (result.status, result.state, result.step_count) == ("completed", 2, 2)
    assert [event["outcome"] for event in result.trace] == ["completed", "completed"]


def test_agent_selects_tools_and_step_limit_stops_a_loop(tmp_path):
    class Driver:
        identity = "counter"
        objective = OBJECTIVE

        def choose(self, state, tools):
            assert tools == ("increment",)
            return "increment" if state < 3 else None

    store = SQLiteRunStore(tmp_path / "runs.sqlite3")
    tool = WorkflowTool("increment", lambda state, key: state + 1)
    runner = WorkflowRunner({"increment": tool}, store, driver=Driver(), max_steps=2, rules=RULES)
    result = runner.start(0)
    assert (result.status, result.state, result.step_count) == ("limit_reached", 2, 2)
    completed = WorkflowRunner(
        {"increment": tool}, store, driver=Driver(), max_steps=3, rules=RULES
    ).start(0)
    assert (completed.status, completed.state, completed.step_count) == ("completed", 3, 3)


def test_forbidden_external_tool_is_never_called(tmp_path):
    calls = []
    tool = WorkflowTool("send", lambda state, key: calls.append(key), external_effect=True)
    runner = WorkflowRunner(
        {"send": tool},
        SQLiteRunStore(tmp_path / "runs.sqlite3"),
        definition=WorkflowDefinition("send", (Step("send", "send"),), "send", OBJECTIVE),
        rules=RULES,
    )
    result = runner.start({"photo_reference": "local://photo"})
    assert result.status == "forbidden"
    assert calls == []


def test_approval_survives_restart_and_uses_one_idempotency_key(tmp_path):
    store = SQLiteRunStore(tmp_path / "runs.sqlite3")
    keys = []
    tool = WorkflowTool("send", lambda state, key: keys.append(key) or state, external_effect=True)
    definition = WorkflowDefinition("send", (Step("send", "send"),), "send", OBJECTIVE)
    first = WorkflowRunner(
        {"send": tool},
        store,
        definition=definition,
        policies={"send": ActionPolicy.APPROVAL},
        rules=RULES,
    ).start({"photo_reference": "local://photo"})
    assert first.status == "awaiting_approval"
    assert keys == []
    resumed = WorkflowRunner(
        {"send": tool},
        SQLiteRunStore(tmp_path / "runs.sqlite3"),
        definition=definition,
        policies={"send": ActionPolicy.APPROVAL},
        rules=RULES,
    )
    done = resumed.resume(first.run_id, approve=True)
    assert done.status == "completed"
    assert len(keys) == 1
    assert "local://photo" not in str(done.trace)


def test_uncertain_external_effect_requires_explicit_resolution(tmp_path):
    store = SQLiteRunStore(tmp_path / "runs.sqlite3")
    keys = []

    def send(state, key):
        keys.append(key)
        if len(keys) == 1:
            raise OSError("connection lost after send")
        return state + 1

    tool = WorkflowTool("send", send, external_effect=True)
    definition = WorkflowDefinition("send", (Step("send", "send"),), "send", OBJECTIVE)
    runner = WorkflowRunner(
        {"send": tool},
        store,
        definition=definition,
        policies={"send": ActionPolicy.AUTOMATIC},
        rules=RULES,
    )
    uncertain = runner.start(0)
    assert uncertain.status == "uncertain"
    assert runner.resume(uncertain.run_id).status == "uncertain"
    assert len(keys) == 1
    completed = runner.resume(uncertain.run_id, resolution="retry")
    assert completed.status == "completed"
    assert completed.state == 1
    assert keys[0] == keys[1]


def test_uncertain_effect_can_be_resolved_without_repeating_tool(tmp_path):
    calls = []

    def send(state, key):
        calls.append(key)
        raise OSError("outcome unknown")

    tool = WorkflowTool("send", send, external_effect=True)
    definition = WorkflowDefinition("send", (Step("send", "send"),), "send", OBJECTIVE)
    runner = WorkflowRunner(
        {"send": tool},
        SQLiteRunStore(tmp_path / "runs.sqlite3"),
        definition=definition,
        policies={"send": ActionPolicy.AUTOMATIC},
        rules=RULES,
    )
    uncertain = runner.start({"submitted": False})
    assert uncertain.status == "uncertain"
    resolved = runner.resume(
        uncertain.run_id, resolution="completed", completed_state={"submitted": True}
    )
    assert (resolved.status, resolved.state) == ("completed", {"submitted": True})
    assert len(calls) == 1


def _payment_runner(tmp_path, tool, policy, **options):
    return WorkflowRunner(
        {"pay": tool},
        SQLiteRunStore(tmp_path / "runs.sqlite3"),
        definition=WorkflowDefinition("pay", (Step("pay", "pay"),), "pay", OBJECTIVE),
        policies={"pay": policy},
        **options,
        rules=RULES,
    )


def _limit(state):
    if state["amount"] > 1000:
        return ActionPolicy.FORBIDDEN
    return ActionPolicy.APPROVAL if state["amount"] > 100 else ActionPolicy.AUTOMATIC


@pytest.mark.parametrize(
    "amount,status,paid",
    [(50, "completed", [50]), (500, "awaiting_approval", []), (5000, "forbidden", [])],
)
def test_policy_can_depend_on_the_state(tmp_path, amount, status, paid):
    calls = []
    tool = WorkflowTool(
        "pay", lambda state, key: calls.append(state["amount"]) or state, external_effect=True
    )
    assert _payment_runner(tmp_path, tool, _limit).start({"amount": amount}).status == status
    assert calls == paid


@pytest.mark.parametrize("rule", [lambda state: "unknown", lambda state: state["missing"]])
def test_policy_that_fails_never_runs_the_tool(tmp_path, rule):
    tool = WorkflowTool("pay", lambda state, key: pytest.fail("the tool ran"), external_effect=True)
    result = _payment_runner(tmp_path, tool, rule).start({"amount": 1})
    assert result.status == "failed"
    assert result.error.startswith("policy pay: ")


def test_reviewer_can_edit_the_state_when_approving(tmp_path):
    calls = []
    tool = WorkflowTool(
        "pay", lambda state, key: calls.append(state["amount"]) or state, external_effect=True
    )
    pending = _payment_runner(tmp_path, tool, _limit).start({"amount": 500})
    restarted = _payment_runner(tmp_path, tool, _limit)
    result = restarted.resume(pending.run_id, approve=True, edited_state={"amount": 300})
    assert (result.status, result.state) == ("completed", {"amount": 300})
    assert calls == [300]
    assert [event["outcome"] for event in result.trace] == [
        "approval_requested",
        "approved_with_edits",
        "effect_started",
        "completed",
    ]


def test_policy_applies_to_the_edited_state(tmp_path):
    tool = WorkflowTool("pay", lambda state, key: pytest.fail("the tool ran"), external_effect=True)
    runner = _payment_runner(tmp_path, tool, _limit)
    pending = runner.start({"amount": 500})
    result = runner.resume(pending.run_id, approve=True, edited_state={"amount": 5000})
    assert (result.status, result.state) == ("forbidden", {"amount": 5000})


@pytest.mark.parametrize("answer", [{}, {"approve": False}])
def test_edited_state_requires_an_approval(tmp_path, answer):
    tool = WorkflowTool("pay", lambda state, key: pytest.fail("the tool ran"), external_effect=True)
    runner = _payment_runner(tmp_path, tool, _limit)
    pending = runner.start({"amount": 500})
    with pytest.raises(ValueError, match="edited state"):
        runner.resume(pending.run_id, edited_state={"amount": 1}, **answer)
    assert runner.resume(pending.run_id) == pending


def test_failed_step_can_be_retried_without_repeating_the_completed_ones(tmp_path):
    calls = []

    def increment(state, key):
        calls.append(key)
        if len(calls) == 2:
            raise TimeoutError("service unavailable")
        return state + 1

    def runner():
        return WorkflowRunner(
            {"increment": WorkflowTool("increment", increment)},
            SQLiteRunStore(tmp_path / "runs.sqlite3"),
            definition=_definition(),
            rules=RULES,
        )

    failed = runner().start(0)
    assert (failed.status, failed.state, failed.step_count) == ("failed", 1, 1)
    assert runner().resume(failed.run_id) == failed
    result = runner().resume(failed.run_id, resolution="retry")
    assert (result.status, result.state, result.step_count, result.error) == ("completed", 2, 2, "")
    assert len(calls) == 3 and calls[1] == calls[2]
    assert [event["outcome"] for event in result.trace] == [
        "completed",
        "failed",
        "retry_authorized",
        "completed",
    ]


def test_failed_driver_and_exhausted_budget_can_be_retried(tmp_path):
    class Driver:
        identity = "counter"
        objective = OBJECTIVE
        available = False

        def choose(self, state, tools):
            if not self.available:
                raise ConnectionError("model unavailable")
            return "increment" if state < 3 else None

    driver = Driver()
    tool = WorkflowTool("increment", lambda state, key: state + 1)

    def runner(max_steps):
        store = SQLiteRunStore(tmp_path / "runs.sqlite3")
        return WorkflowRunner(
            {"increment": tool}, store, driver=driver, max_steps=max_steps, rules=RULES
        )

    failed = runner(2).start(0)
    assert (failed.status, failed.state) == ("failed", 0)
    driver.available = True
    limited = runner(2).resume(failed.run_id, resolution="retry")
    assert (limited.status, limited.state) == ("limit_reached", 2)
    result = runner(3).resume(failed.run_id, resolution="retry")
    assert (result.status, result.state, result.step_count) == ("completed", 3, 3)


@pytest.mark.parametrize(
    "answer", [{"approve": True}, {"resolution": "completed", "completed_state": 1}]
)
def test_failed_run_accepts_only_a_retry(tmp_path, answer):
    def fail(state, key):
        raise ValueError("broken")

    runner = WorkflowRunner(
        {"increment": WorkflowTool("increment", fail)},
        SQLiteRunStore(tmp_path / "runs.sqlite3"),
        definition=_definition(),
        rules=RULES,
    )
    failed = runner.start(0)
    with pytest.raises(ValueError):
        runner.resume(failed.run_id, **answer)
    assert runner.resume(failed.run_id) == failed


@pytest.mark.parametrize("resolution", ["retry", "completed"])
def test_final_runs_cannot_be_retried(tmp_path, resolution):
    tool = WorkflowTool("pay", lambda state, key: state)
    completed = _payment_runner(tmp_path, tool, ActionPolicy.AUTOMATIC).start(0)
    forbidden = _payment_runner(tmp_path, tool, ActionPolicy.FORBIDDEN).start(0)
    runner = _payment_runner(tmp_path, tool, ActionPolicy.APPROVAL)
    rejected = runner.resume(runner.start(0).run_id, approve=False)
    assert [r.status for r in (completed, forbidden, rejected)] == [
        "completed",
        "forbidden",
        "rejected",
    ]
    for result in (completed, forbidden, rejected):
        with pytest.raises(ValueError, match="not waiting"):
            runner.resume(result.run_id, resolution=resolution)


def test_durable_driver_and_approval(tmp_path):
    from aware import ExecutionManifest, Journal
    from aware.config import resolve

    cfg, origins = resolve({"max_steps": 120, "max_model_calls": 60}, {}, tmp_path / "none")
    journal = Journal(tmp_path / "operations", RULES)
    manifest = ExecutionManifest("loop", cfg, origins, OBJECTIVE)
    store = SQLiteRunStore(tmp_path / "states")
    calls = []

    class Driver:
        identity = "loop"
        objective = OBJECTIVE

        def choose(self, state, tools):
            calls.append(state)
            return "next" if state < 40 else None

    def runner():
        return WorkflowRunner(
            {"next": WorkflowTool("next", lambda state, key: state + 1)},
            store,
            session=journal.open("loop", manifest),
            driver=Driver(),
            model_driver=True,
            policies={"next": ActionPolicy.APPROVAL},
        )

    result = runner().start(0)
    for _ in range(40):
        assert result.status == "awaiting_approval"
        result = runner().resume("loop", approve=True)
    assert result.state == 40
    assert result.status == "completed"
    assert calls == list(range(41))
    with journal.transaction() as db:
        assert db.execute("select calls from runs").fetchone() == (41,)


def test_durable_runner_retry(tmp_path):
    from aware import ExecutionManifest, Journal
    from aware.config import resolve

    cfg, origins = resolve({"approval_policy": "automatic"}, {}, tmp_path / "none")
    session = Journal(tmp_path / "ops", RULES).open(
        "test", ExecutionManifest("v1", cfg, origins, OBJECTIVE)
    )
    calls = []

    def invoke(state, key):
        calls.append(key)
        if len(calls) == 1:
            raise TimeoutError
        return state + 1

    runner = WorkflowRunner(
        {"increment": WorkflowTool("increment", invoke, external_effect=True)},
        SQLiteRunStore(tmp_path / "state"),
        definition=_definition(),
        session=session,
        model_tools=("increment",),
        policies={"increment": ActionPolicy.APPROVAL},
    )
    assert runner.start(0).status == "uncertain"
    assert runner.resume("test", resolution="retry").state == 2
    assert calls[0] == calls[1] != calls[2]

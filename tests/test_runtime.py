from aware import (
    ActionPolicy,
    SQLiteRunStore,
    Step,
    WorkflowDefinition,
    WorkflowRunner,
    WorkflowTool,
)


def _definition():
    return WorkflowDefinition("twice", (Step("first", "increment", "second"),
                                        Step("second", "increment")), "first")


def test_fixed_workflow_persists_transitions_and_trace(tmp_path):
    store = SQLiteRunStore(tmp_path / "runs.sqlite3")
    tool = WorkflowTool("increment", lambda state, key: state + 1)
    result = WorkflowRunner({"increment": tool}, store, definition=_definition()).start(0)
    assert (result.status, result.state, result.step_count) == ("completed", 2, 2)
    assert [event["outcome"] for event in result.trace] == ["completed", "completed"]


def test_agent_selects_tools_and_step_limit_stops_a_loop(tmp_path):
    class Driver:
        identity = "counter"

        def choose(self, state, tools):
            assert tools == ("increment",)
            return "increment" if state < 3 else None

    store = SQLiteRunStore(tmp_path / "runs.sqlite3")
    tool = WorkflowTool("increment", lambda state, key: state + 1)
    runner = WorkflowRunner({"increment": tool}, store, driver=Driver(), max_steps=2)
    result = runner.start(0)
    assert (result.status, result.state, result.step_count) == ("limit_reached", 2, 2)
    completed = WorkflowRunner(
        {"increment": tool}, store, driver=Driver(), max_steps=3
    ).start(0)
    assert (completed.status, completed.state, completed.step_count) == ("completed", 3, 3)


def test_forbidden_external_tool_is_never_called(tmp_path):
    calls = []
    tool = WorkflowTool("send", lambda state, key: calls.append(key), external_effect=True)
    runner = WorkflowRunner({"send": tool}, SQLiteRunStore(tmp_path / "runs.sqlite3"),
                            definition=WorkflowDefinition("send", (Step("send", "send"),), "send"))
    result = runner.start({"photo_reference": "local://photo"})
    assert result.status == "forbidden"
    assert calls == []


def test_approval_survives_restart_and_uses_one_idempotency_key(tmp_path):
    store = SQLiteRunStore(tmp_path / "runs.sqlite3")
    keys = []
    tool = WorkflowTool("send", lambda state, key: (keys.append(key) or state), external_effect=True)
    definition = WorkflowDefinition("send", (Step("send", "send"),), "send")
    first = WorkflowRunner({"send": tool}, store, definition=definition,
                           policies={"send": ActionPolicy.APPROVAL}).start({"photo_reference": "local://photo"})
    assert first.status == "awaiting_approval"
    assert keys == []
    resumed = WorkflowRunner({"send": tool}, SQLiteRunStore(tmp_path / "runs.sqlite3"),
                             definition=definition, policies={"send": ActionPolicy.APPROVAL})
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
    definition = WorkflowDefinition("send", (Step("send", "send"),), "send")
    runner = WorkflowRunner({"send": tool}, store, definition=definition,
                            policies={"send": ActionPolicy.AUTOMATIC})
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
    definition = WorkflowDefinition("send", (Step("send", "send"),), "send")
    runner = WorkflowRunner(
        {"send": tool}, SQLiteRunStore(tmp_path / "runs.sqlite3"),
        definition=definition, policies={"send": ActionPolicy.AUTOMATIC},
    )
    uncertain = runner.start({"submitted": False})
    assert uncertain.status == "uncertain"
    resolved = runner.resume(
        uncertain.run_id, resolution="completed", completed_state={"submitted": True}
    )
    assert (resolved.status, resolved.state) == ("completed", {"submitted": True})
    assert len(calls) == 1

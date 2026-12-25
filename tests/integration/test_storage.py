import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, replace
from threading import Barrier

import pytest

from aware import (
    ActionPolicy,
    CampaignRecord,
    CaseReservation,
    SQLiteBenchmarkStore,
    SQLiteRunStore,
    Step,
    WorkflowRunner,
    WorkflowTool,
)
from aware.benchmark import BenchmarkRunner
from aware.contracts import WorkflowDefinition
from aware.evaluation import EvaluationCase, EvaluationResult, binary_metrics
from tests.objectives import OBJECTIVE, RULES


class MemoryRunStore:
    def __init__(self):
        self.rows = {}
        self.trace = {}

    def create(self, row):
        if row["run_id"] in self.rows:
            raise ValueError("duplicate run")
        self.rows[row["run_id"]] = dict(row)
        self.trace[row["run_id"]] = []

    def load(self, run_id):
        return dict(self.rows[run_id])

    def save(self, row, *, event=None):
        self.rows[row["run_id"]] = dict(row)
        if event:
            self.trace[row["run_id"]].append(
                {"step_count": row["step_count"], "tool": event[0], "outcome": event[1]}
            )

    def events(self, run_id):
        return tuple(dict(event) for event in self.trace[run_id])


class MemoryBenchmarkStore:
    def __init__(self):
        self.campaigns = {}
        self.outcomes = {}

    def register(self, campaign):
        if self.campaigns.setdefault(campaign.campaign_id, campaign) != campaign:
            raise ValueError("campaign identity or configurations changed during resume")

    def reserve(self, campaign_id, configuration, case_id):
        key = (campaign_id, configuration, case_id)
        if key in self.outcomes:
            return replace(self.outcomes[key], claimed=False)
        result = CaseReservation(True, "uncertain", None)
        self.outcomes[key] = result
        return result

    def record_result(self, campaign_id, configuration, case_id, result):
        self.outcomes[campaign_id, configuration, case_id] = CaseReservation(
            False, "completed", result
        )

    def resolve(self, campaign_id, configuration, case_id, *, result):
        key = (campaign_id, configuration, case_id)
        if key not in self.outcomes or self.outcomes[key].status != "uncertain":
            raise ValueError("case has no uncertain execution to resolve")
        if result is None:
            del self.outcomes[key]
        else:
            self.record_result(*key, result)


def test_custom_state_codec_and_memory_checkpoint_survive_runner_restart():
    @dataclass(frozen=True)
    class State:
        count: int

    class Codec:
        def encode(self, value: State) -> str:
            return str(value.count)

        def decode(self, value: str) -> State:
            return State(int(value))

    store = MemoryRunStore()
    definition = WorkflowDefinition("count", (Step("count", "increment"),), "count", OBJECTIVE)
    tools = {"increment": WorkflowTool("increment", lambda state, key: State(state.count + 1))}
    first = WorkflowRunner[State](
        tools,
        store,
        definition=definition,
        codec=Codec(),
        policies={"increment": ActionPolicy.APPROVAL},
        rules=RULES,
    ).start(State(2))
    assert first.status == "awaiting_approval"
    assert store.load(first.run_id)["state"] == "2"
    restarted = WorkflowRunner[State](
        tools, store, definition=definition, codec=Codec(), rules=RULES
    )
    result = restarted.resume(first.run_id, approve=True)
    assert result.state == State(3)
    assert result.status == "completed"
    assert restarted.resume(first.run_id) == result


def test_benchmark_memory_store_resumes_and_resolves_without_sqlite():
    store = MemoryBenchmarkStore()
    calls = []

    def execute(config, value):
        calls.append(value)
        if value == "second":
            raise KeyboardInterrupt
        return True

    def runner():
        return BenchmarkRunner(
            store,
            dataset_id="data",
            workflow_id="workflow",
            evaluator_id="binary-v1",
            execute=execute,
            evaluate=lambda case, output: EvaluationResult(case.case_id, "completed", output),
            aggregate=binary_metrics,
        )

    cases = (
        EvaluationCase("one", "first", True, True),
        EvaluationCase("two", "second", False, True),
    )
    with pytest.raises(KeyboardInterrupt):
        runner().run("campaign", cases, {"config": {}})
    with pytest.raises(RuntimeError, match="uncertain"):
        runner().run("campaign", cases, {"config": {}})
    runner().resolve_uncertain(
        "campaign", "config", "two", result=EvaluationResult("two", "completed", False)
    )
    report = runner().run("campaign", cases, {"config": {}})
    assert report.metrics["config"]["accuracy"] == 1
    assert calls == ["first", "second"]


def test_sqlite_checkpoint_and_event_are_one_transaction(tmp_path):
    store = SQLiteRunStore(tmp_path / "runs.sqlite3")
    row = {
        "run_id": "run",
        "workflow_id": "workflow",
        "status": "ready",
        "state": "0",
        "step_count": 0,
        "next_step": "first",
        "pending_tool": None,
        "approved": 0,
        "error": "",
    }
    store.create(row)
    with closing(sqlite3.connect(store.path)) as connection, connection:
        connection.execute(
            "CREATE TRIGGER reject_event BEFORE INSERT ON events "
            "BEGIN SELECT RAISE(ABORT, 'event unavailable'); END"
        )
    with pytest.raises(sqlite3.IntegrityError, match="event unavailable"):
        store.save({**row, "state": "1", "step_count": 1}, event=("increment", "completed"))
    assert store.load("run") == row
    assert store.events("run") == ()


def test_sqlite_case_reservations_have_a_single_owner(tmp_path):
    path = tmp_path / "campaign.sqlite3"
    store = SQLiteBenchmarkStore(path)
    store.register(CampaignRecord("campaign", "data", "cases", "workflow", "evaluator", "{}"))
    barrier = Barrier(2)

    def reserve(_):
        independent = SQLiteBenchmarkStore(path)
        barrier.wait(timeout=5)
        return independent.reserve("campaign", "config", "one")

    with ThreadPoolExecutor(max_workers=2) as pool:
        reservations = tuple(pool.map(reserve, range(2)))
    assert sorted(row.claimed for row in reservations) == [False, True]
    assert all(row.status == "uncertain" and row.result is None for row in reservations)


def test_sqlite_stores_close_every_connection(tmp_path, monkeypatch):
    connect = sqlite3.connect
    opened = []

    def recording_connect(*args, **kwargs):
        opened.append(connect(*args, **kwargs))
        return opened[-1]

    monkeypatch.setattr(sqlite3, "connect", recording_connect)
    runs = SQLiteRunStore(tmp_path / "runs.sqlite3")
    row = {
        "run_id": "run",
        "workflow_id": "workflow",
        "status": "ready",
        "state": "0",
        "step_count": 0,
        "next_step": None,
        "pending_tool": None,
        "approved": 0,
        "error": "",
    }
    runs.create(row)
    runs.load("run")
    runs.save(row, event=("increment", "completed"))
    runs.events("run")
    campaigns = SQLiteBenchmarkStore(tmp_path / "campaigns.sqlite3")
    campaigns.register(CampaignRecord("campaign", "data", "cases", "workflow", "evaluator", "{}"))
    campaigns.reserve("campaign", "config", "one")
    campaigns.record_result("campaign", "config", "one", "{}")
    campaigns.reserve("campaign", "config", "two")
    campaigns.resolve("campaign", "config", "two", result=None)
    assert len(opened) == 11
    for connection in opened:
        with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
            connection.execute("SELECT 1")

import hashlib
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from aware import ActionPolicy, SQLiteBenchmarkStore, SQLiteRunStore, Step, WorkflowDefinition
from aware.benchmark import BenchmarkRunner
from aware.contracts import WorkflowTool
from aware.evaluation import EvaluationCase, EvaluationResult, binary_metrics
from aware.runtime import WorkflowRunner
from tests.objectives import OBJECTIVE, RULES


def _restore(tmp_path, name):
    path = tmp_path / f"{name}.sqlite3"
    with closing(sqlite3.connect(path)) as connection:
        connection.executescript((Path(__file__).parent / "fixtures" / f"{name}.sql").read_text())
    return path


def _schema(path):
    with closing(sqlite3.connect(path)) as connection:
        return connection.execute("SELECT name,sql FROM sqlite_master ORDER BY name").fetchall()


def test_legacy_completed_approval_and_uncertain_runs(tmp_path):
    path = _restore(tmp_path, "legacy_runs")
    schema = _schema(path)
    calls = []

    def send(state, key):
        calls.append(key)
        return state + 1

    def completed_step(state, key):
        pytest.fail("the completed first step must not run again")

    def runner():
        return WorkflowRunner(
            {
                "increment": WorkflowTool("increment", completed_step),
                "send": WorkflowTool("send", send, True),
            },
            SQLiteRunStore(path),
            definition=WorkflowDefinition(
                "legacy-run-v1",
                (Step("first", "increment", "send"), Step("send", "send")),
                "first",
                OBJECTIVE,
            ),
            policies={"send": ActionPolicy.APPROVAL},
            rules=RULES,
        )

    completed = runner().resume("done")
    assert (completed.status, completed.state, completed.step_count) == ("completed", 2, 2)
    assert runner().resume("approval").status == "awaiting_approval"
    assert runner().resume("uncertain").status == "uncertain"
    assert calls == []
    assert runner().resume("approval", approve=True).state == 2
    assert calls == [hashlib.sha256(b"approval:1:send").hexdigest()]
    resolved = runner().resume("uncertain", resolution="completed", completed_state=2)
    assert (resolved.status, resolved.state, resolved.step_count) == ("completed", 2, 2)
    assert len(calls) == 1
    assert _schema(path) == schema


def test_legacy_uncertain_retry_keeps_original_idempotency_key(tmp_path):
    path = _restore(tmp_path, "legacy_runs")
    calls = []
    tool = WorkflowTool("send", lambda state, key: calls.append(key) or state + 1, True)
    runner = WorkflowRunner(
        {
            "increment": WorkflowTool("increment", lambda state, key: pytest.fail("replayed")),
            "send": tool,
        },
        SQLiteRunStore(path),
        definition=WorkflowDefinition(
            "legacy-run-v1",
            (Step("first", "increment", "send"), Step("send", "send")),
            "first",
            OBJECTIVE,
        ),
        policies={"send": ActionPolicy.AUTOMATIC},
        rules=RULES,
    )
    assert runner.resume("uncertain", resolution="retry").status == "completed"
    assert calls == [hashlib.sha256(b"uncertain:1:send").hexdigest()]


@pytest.mark.parametrize("retry", [False, True])
def test_legacy_partial_campaign_preserves_fingerprints_and_completed_cases(tmp_path, retry):
    path = _restore(tmp_path, "legacy_benchmark")
    schema = _schema(path)
    calls = []
    cases = (
        EvaluationCase("one", "first", True, True),
        EvaluationCase("two", "second", False, True),
        EvaluationCase("three", "third"),
    )
    runner = BenchmarkRunner(
        SQLiteBenchmarkStore(path),
        dataset_id="legacy-data",
        workflow_id="legacy-workflow",
        evaluator_id="legacy-evaluator",
        execute=lambda config, value: calls.append(value) or False,
        evaluate=lambda case, output: EvaluationResult(case.case_id, "completed", output, 0.2),
        aggregate=binary_metrics,
    )
    with pytest.raises(RuntimeError, match="uncertain"):
        runner.run("legacy-campaign", cases, {"config": {}})
    assert calls == []
    runner.resolve_uncertain(
        "legacy-campaign",
        "config",
        "two",
        retry=retry,
        result=None if retry else EvaluationResult("two", "completed", False, 0.2),
    )
    report = runner.run("legacy-campaign", cases, {"config": {}})
    assert calls == (["second", "third"] if retry else ["third"])
    assert (
        report.case_fingerprint
        == "78c3e8e06a637924185266ecb803cfc1ccc7bfc29c341fc61604279e85cca489"
    )
    assert report.configuration_ids == {
        "config": "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"
    }
    assert report.metrics["config"]["accuracy"] == 1
    assert report.metrics["config"]["brier_score"] == pytest.approx(0.04)
    assert runner.run("legacy-campaign", cases, {"config": {}}) == report
    assert _schema(path) == schema

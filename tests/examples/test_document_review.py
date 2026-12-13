import sqlite3
from contextlib import closing

from aware import SQLiteRunStore
from aware.benchmark import validate_predeployment
from aware.matching import MatchingWorkflow
from examples.document_review import (
    Document,
    ReviewRule,
    document_pipeline,
    document_runner,
    run_demo,
)


def test_document_review_requires_approval_inside_the_subworkflow(tmp_path):
    path = tmp_path / "review.sqlite3"
    first = document_runner(SQLiteRunStore(path)).start(
        {"document": {"number": "local-1", "text": "Security and privacy. Synthetic text."}}
    )
    assert first.status == "awaiting_approval"
    assert first.step_count == 3
    assert first.state["matched_rules"] == ["security"]
    assert first.state["summary"] == "Security and privacy"
    assert "disposition" not in first.state
    assert SQLiteRunStore(path).load(first.run_id)["next_step"] == "review/publish"
    result = document_runner(SQLiteRunStore(path)).resume(first.run_id, approve=True)
    assert (result.status, result.step_count, result.state["disposition"]) == (
        "completed",
        4,
        "published",
    )
    assert "Synthetic text" not in str(result.trace)


def test_document_demo_evaluates_structured_results_and_reuses_completed_cases(tmp_path):
    report = run_demo(tmp_path)
    assert report.metrics["local"]["state_valid"] == 1
    assert report.metrics["local"]["state_valid_denominator"] == 2
    assert validate_predeployment(report, minimum={"state_valid": 1, "coverage": 1})["passed"]
    assert all(
        row.prediction is None and row.probability is None for row in report.results["local"]
    )
    assert run_demo(tmp_path) == report
    with closing(sqlite3.connect(tmp_path / "workflows.sqlite3")) as connection:
        assert connection.execute("SELECT count(*) FROM runs").fetchone() == (2,)
        states = connection.execute("SELECT step_count FROM runs ORDER BY step_count").fetchall()
    assert states == [(3,), (4,)]


def test_documents():
    flow = MatchingWorkflow(document_pipeline())
    rules = {k: ReviewRule(k) for k in ("privacy", "security")}
    rows = flow.run_batch(
        rules,
        [
            Document("d1", "security privacy"),
            Document("d2", "security privacy"),
            Document("d3", "expense"),
        ],
        excluded_by_id={"d2": ["privacy"]},
    )
    assert [r.candidates.identities for r in rows] == [("privacy", "security"), ("security",), ()]

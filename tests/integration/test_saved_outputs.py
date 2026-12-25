import pytest

from aware import SQLiteBenchmarkStore
from aware.benchmark import BenchmarkRunner
from aware.evaluation import EvaluationCase, EvaluationResult, ranking_result, state_metrics


def test_recover_output_then_rescore_without_execution(tmp_path):
    executions = []
    scores = []

    def execute(config, inputs):
        executions.append(inputs)
        return {"value": inputs}

    def evaluate(case, output):
        scores.append(case.case_id)
        if len(scores) == 1:
            raise RuntimeError("interrupted evaluator")
        return EvaluationResult(case.case_id, "completed", metrics={"n": output["value"]})

    def runner(version):
        return BenchmarkRunner(
            SQLiteBenchmarkStore(tmp_path / "db"),
            dataset_id="inputs",
            evaluator_id=version,
            workflow_id="example",
            execute=execute,
            evaluate=evaluate,
            aggregate=state_metrics,
        )

    args = ("trial", [EvaluationCase("x", 2)], {"a": {}})
    first = runner("v1").run(*args)
    assert first.results["a"][0].status == "failed"
    second = runner("v1").run(*args)
    assert second.results["a"][0].metrics == {"n": 2}
    assert executions == [2]
    assert runner("v2").reevaluate(*args).metrics == second.metrics
    assert executions == [2]
    with pytest.raises(ValueError):
        runner("v2").reevaluate("trial", [EvaluationCase("x", 42)], {"a": {}})
    assert runner("v1").run(*args, repetition="2").repetition == "2"
    assert executions == [2, 2]


def test_reevaluate_keeps_all_cases_after_execution_failure(tmp_path):
    executions = []

    def execute(config, value):
        executions.append(value)
        if value is None:
            raise RuntimeError("execution failed")
        return value

    def runner(version):
        return BenchmarkRunner(
            SQLiteBenchmarkStore(tmp_path / "db"),
            dataset_id="inputs",
            workflow_id="ranking",
            evaluator_id=version,
            execute=execute,
            evaluate=lambda case, ids: ranking_result(
                case.case_id,
                ids,
                set(case.reference) if case.reference_available else None,
                cutoffs=(1,),
            ),
            aggregate=state_metrics,
        )

    cases = [
        EvaluationCase("hit", ["a"], ["a"], True),
        EvaluationCase("unknown", ["b"], reference_available=False),
        EvaluationCase("empty", [], ["a"], True),
        EvaluationCase("failure", None, ["a"], True),
    ]
    args = ("trial", cases, {"a": {}})
    runner("v1").run(*args)
    archive = SQLiteBenchmarkStore(tmp_path / "db").outputs
    archive.save_failure(("trial", "a", "hit"), "stale")
    report = runner("v2").reevaluate(*args)
    assert executions == [["a"], ["b"], [], None]
    assert [(row.case_id, row.status) for row in report.results["a"]] == [
        ("hit", "completed"),
        ("unknown", "completed"),
        ("empty", "empty"),
        ("failure", "failed"),
    ]
    assert report.metrics["a"] == {
        "cases": 4,
        "reference_available": 3,
        "reference_missing": 1,
        "completed": 2,
        "abstained": 0,
        "rejected": 0,
        "empty": 1,
        "failed": 1,
        "coverage": 1 / 3,
        "P@1": 0.5,
        "R@1": 0.5,
        "P@1_denominator": 2,
        "R@1_denominator": 2,
    }
    with pytest.raises(ValueError, match="Execution input changed"):
        runner("v2").reevaluate("trial", [EvaluationCase("failure", 42)], {"a": {}})
    with pytest.raises(ValueError, match="No saved output"):
        runner("v2").reevaluate("trial", [EvaluationCase("new", None)], {"a": {}})

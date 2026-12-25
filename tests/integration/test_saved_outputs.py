import pytest

from aware import SQLiteBenchmarkStore
from aware.benchmark import BenchmarkRunner
from aware.evaluation import EvaluationCase, EvaluationResult, state_metrics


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

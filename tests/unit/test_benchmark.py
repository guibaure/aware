import pytest

from aware.benchmark import (
    BenchmarkRunner,
    compare_baseline,
    paired_comparison,
    validate_predeployment,
)
from aware.evaluation import (
    EvaluationCase,
    EvaluationResult,
    binary_comparison,
    binary_metrics,
    state_metrics,
)
from aware.storage import SQLiteBenchmarkStore


def test_campaign_uses_same_cases_and_resumes_without_reexecution(tmp_path):
    cases = (
        EvaluationCase("yes", {"text": "yes"}, True, True),
        EvaluationCase("no", {"text": "no"}, False, True),
        EvaluationCase("unlabelled", {"text": "unknown"}),
    )
    calls = []

    def execute(config, value):
        calls.append((config, value["text"]))
        return config[value["text"]]

    def evaluate(case, output):
        return EvaluationResult(case.case_id, "completed", output[0], output[1])

    runner = BenchmarkRunner(
        SQLiteBenchmarkStore(tmp_path / "campaign.sqlite3"),
        dataset_id="casting-labels-v1",
        workflow_id="casting-v1",
        evaluator_id="director-v1",
        execute=execute,
        evaluate=evaluate,
        aggregate=binary_metrics,
    )
    configs = {
        "first": {"yes": (True, 0.8), "no": (False, 0.2), "unknown": (True, 0.5)},
        "second": {"yes": (True, 0.9), "no": (True, 0.7), "unknown": (False, 0.3)},
    }
    report = runner.run("campaign", cases, configs)
    assert len(calls) == 6
    assert runner.run("campaign", cases, configs).metrics == report.metrics
    assert len(calls) == 6
    assert report.metrics["first"]["reference_missing"] == 1
    assert report.metrics["first"]["brier_denominator"] == 2
    assert report.metrics["first"]["precision_denominator"] == 1
    assert (
        paired_comparison(report, "first", "second", compare=binary_comparison)["paired_cases"] == 2
    )
    assert validate_predeployment(report, minimum={"coverage": 1})["passed"]
    with pytest.raises(ValueError, match="changed during resume"):
        runner.run("campaign", cases, {"first": configs["first"]})


def test_baseline_rejects_incompatible_references(tmp_path):
    def evaluate(case, output):
        return EvaluationResult(case.case_id, "completed", output, 0.8)

    runner = BenchmarkRunner(
        SQLiteBenchmarkStore(tmp_path / "runs.sqlite3"),
        dataset_id="dataset",
        workflow_id="workflow",
        evaluator_id="evaluator",
        execute=lambda config, value: config,
        evaluate=evaluate,
        aggregate=binary_metrics,
    )
    first = runner.run("first", (EvaluationCase("one", "brief", True, True),), {"a": True})
    second = runner.run("second", (EvaluationCase("one", "brief", False, True),), {"a": True})
    with pytest.raises(ValueError, match="incompatible"):
        compare_baseline(second, first, metrics=("accuracy",))


def test_custom_evaluator_checks_final_state_without_prediction(tmp_path):
    cases = (EvaluationCase("one", {"job": 1}, {"saved": True}, True),)
    runner = BenchmarkRunner(
        SQLiteBenchmarkStore(tmp_path / "states.sqlite3"),
        dataset_id="state-set",
        workflow_id="save",
        evaluator_id="state-check",
        execute=lambda config, value: {"saved": True},
        evaluate=lambda case, output: EvaluationResult(
            case.case_id, "completed", metrics={"state_valid": float(output == case.reference)}
        ),
        aggregate=state_metrics,
    )
    report = runner.run("states", cases, {"config": {}})
    assert report.metrics["config"]["state_valid"] == 1
    assert report.metrics["config"]["state_valid_denominator"] == 1
    assert not validate_predeployment(report, minimum={"state_valid": 1.1})["passed"]
    assert validate_predeployment(report, minimum={"state_valid": 1})["passed"]
    next_report = runner.run("states-next", cases, {"config": {}})
    assert (
        compare_baseline(next_report, report, metrics=("state_valid",))["config"]["state_valid"]
        == 0
    )


def test_uncertain_case_requires_resolution_before_resume(tmp_path):
    calls = []

    def execute(config, value):
        calls.append(value)
        raise KeyboardInterrupt

    runner = BenchmarkRunner(
        SQLiteBenchmarkStore(tmp_path / "interrupted.sqlite3"),
        dataset_id="dataset",
        workflow_id="workflow",
        evaluator_id="evaluator",
        execute=execute,
        evaluate=lambda case, output: EvaluationResult(case.case_id, "completed", output),
        aggregate=binary_metrics,
    )
    cases = (EvaluationCase("one", "brief", True, True),)
    with pytest.raises(KeyboardInterrupt):
        runner.run("campaign", cases, {"config": {}})
    with pytest.raises(RuntimeError, match="uncertain benchmark execution"):
        runner.run("campaign", cases, {"config": {}})
    assert calls == ["brief"]
    runner.resolve_uncertain(
        "campaign", "config", "one", result=EvaluationResult("one", "completed", True, 0.8)
    )
    report = runner.run("campaign", cases, {"config": {}})
    assert report.metrics["config"]["accuracy"] == 1
    assert calls == ["brief"]


def _report(cases, left, right, metrics=None):
    from aware.benchmark import BenchmarkReport

    return BenchmarkReport(
        "campaign",
        "data",
        "fingerprint",
        "workflow",
        "evaluator",
        {"left": "a", "right": "b"},
        tuple(cases),
        {"left": tuple(left), "right": tuple(right)},
        metrics or {},
    )


def test_custom_comparator_receives_aligned_cases_without_implicit_filtering():
    cases = (EvaluationCase("one", "input"), EvaluationCase("two", "input", {}, True))
    left = (EvaluationResult("two", "failed"), EvaluationResult("one", "abstained"))
    right = (EvaluationResult("one", "empty"), EvaluationResult("two", "completed"))
    seen = []

    def compare(pairs):
        seen.extend(pairs)
        return {"changed_status": sum(a.status != b.status for _, a, b in pairs)}

    result = paired_comparison(_report(cases, left, right), "left", "right", compare=compare)
    assert result == {"changed_status": 2}
    assert [case.case_id for case, _, _ in seen] == ["one", "two"]
    assert all(case.case_id == a.case_id == b.case_id for case, a, b in seen)
    assert [case.reference_available for case, _, _ in seen] == [False, True]


@pytest.mark.parametrize(
    "left_ids,right_ids",
    [
        (("one", "one"), ("one", "two")),
        (("one",), ("one", "two")),
        (("one", "other"), ("one", "two")),
        (("one", "two"), ("one", "one")),
        (("one", "two"), ("one",)),
        (("one", "two"), ("one", "two", "extra")),
    ],
)
def test_comparison_rejects_inexact_result_sets_before_the_callback(left_ids, right_ids):
    calls = []
    report = _report(
        (EvaluationCase("one", 1), EvaluationCase("two", 2)),
        [EvaluationResult(key, "completed") for key in left_ids],
        [EvaluationResult(key, "completed") for key in right_ids],
    )
    with pytest.raises(ValueError, match="exactly once"):
        paired_comparison(report, "left", "right", compare=lambda pairs: calls.append(pairs))
    assert calls == []


def test_comparison_rejects_duplicate_cases_before_the_callback():
    row = EvaluationResult("same", "completed")
    report = _report((EvaluationCase("same", 1), EvaluationCase("same", 2)), (row,), (row,))
    with pytest.raises(ValueError, match="unique identities"):
        paired_comparison(report, "left", "right", compare=lambda pairs: pytest.fail("compared"))


def test_binary_comparator_preserves_accuracy_and_brier_calculations():
    cases = (
        EvaluationCase("yes", "", True, True),
        EvaluationCase("no", "", False, True),
        EvaluationCase("missing", ""),
        EvaluationCase("failed", "", True, True),
    )
    left = (
        EvaluationResult("yes", "completed", True, 0.8),
        EvaluationResult("no", "completed", False, 0.2),
        EvaluationResult("missing", "completed", None),
        EvaluationResult("failed", "failed"),
    )
    right = (
        EvaluationResult("yes", "completed", True, 0.9),
        EvaluationResult("no", "completed", True, 0.7),
        EvaluationResult("missing", "completed", None),
        EvaluationResult("failed", "completed", True, 1),
    )
    result = paired_comparison(
        _report(cases, left, right), "left", "right", compare=binary_comparison
    )
    assert result == {
        "paired_cases": 2,
        "probability_pairs": 2,
        "accuracy_difference": -0.5,
        "brier_difference": pytest.approx(0.21),
    }


def test_identifier_comparator_keeps_empty_references_distinct_from_missing():
    from aware.evaluation import identifier_set_comparison

    cases = (EvaluationCase("empty", "", [], True), EvaluationCase("missing", ""))
    left = (
        EvaluationResult("empty", "completed", []),
        EvaluationResult("missing", "completed", ["ignored"]),
    )
    right = (
        EvaluationResult("empty", "completed", ["false-positive"]),
        EvaluationResult("missing", "completed", ["also-ignored"]),
    )
    result = paired_comparison(
        _report(cases, left, right), "left", "right", compare=identifier_set_comparison
    )
    assert result["paired_cases"] == 1
    assert result["left"] == {"expected": 0, "proposed": 0, "correct": 0}
    assert result["right"] == {"expected": 0, "proposed": 1, "correct": 0}
    assert result["precision_difference"] is result["recall_difference"] is None


def test_structured_result_uses_custom_metrics_for_aggregation_and_comparison(tmp_path):
    def evaluate(case, output):
        return EvaluationResult(
            case.case_id, "completed", metrics={"field_count": float(len(output["fields"]))}
        )

    runner = BenchmarkRunner(
        SQLiteBenchmarkStore(tmp_path / "structured.sqlite3"),
        dataset_id="documents",
        workflow_id="extract-v1",
        evaluator_id="field-count-v1",
        execute=lambda config, value: {"fields": value[: config["limit"]]},
        evaluate=evaluate,
        aggregate=state_metrics,
    )
    cases = (EvaluationCase("one", ["title", "author"]),)
    configurations = {"left": {"limit": 1}, "right": {"limit": 2}}
    report = runner.run("fields", cases, configurations)
    comparison = paired_comparison(
        report,
        "left",
        "right",
        compare=lambda pairs: {
            "field_gain": sum(
                b.metrics["field_count"] - a.metrics["field_count"] for _, a, b in pairs
            )
        },
    )
    assert comparison == {"field_gain": 1}
    assert report.metrics["right"]["field_count"] == 2
    assert all(
        row.prediction is None and row.probability is None
        for rows in report.results.values()
        for row in rows
    )
    assert validate_predeployment(report, minimum={"field_count": 1})["passed"]
    assert runner.run("fields", cases, configurations) == report


def test_baseline_compares_only_explicit_metrics_including_integer_counts():
    from dataclasses import replace

    baseline = _report((), (), (), metrics={"left": {"count": 1, "coverage": 0.5}})
    candidate = replace(baseline, metrics={"left": {"count": 3, "coverage": 1.0}})
    assert compare_baseline(candidate, baseline, metrics=("count", "missing")) == {
        "left": {"count": 2, "missing": None}
    }


@pytest.mark.parametrize(
    "identity", ["dataset_id", "case_fingerprint", "workflow_id", "evaluator_id"]
)
def test_baseline_checks_each_report_identity(identity):
    from dataclasses import replace

    baseline = _report((), (), (), metrics={"left": {"score": 1}})
    with pytest.raises(ValueError, match="incompatible"):
        compare_baseline(replace(baseline, **{identity: "different"}), baseline, metrics=("score",))


@pytest.mark.parametrize(
    "metrics",
    [{}, {"quality": None}, {"quality": float("nan")}, {"quality": float("inf")}, {"quality": "1"}],
)
def test_predeployment_fails_missing_or_undefined_metrics(metrics):
    report = _report((), (), (), metrics={"left": metrics})
    assert not validate_predeployment(report, minimum={"quality": 0})["passed"]
    assert not validate_predeployment(report, maximum={"quality": 1})["passed"]


def test_predeployment_requires_explicit_bounds_and_applies_both_sides():
    report = _report((), (), (), metrics={"left": {"quality": 0.8}})
    with pytest.raises(ValueError, match="explicit nonempty policy"):
        validate_predeployment(report)
    with pytest.raises(ValueError, match="finite"):
        validate_predeployment(report, minimum={"quality": float("nan")})
    assert validate_predeployment(report, minimum={"quality": 0.8}, maximum={"quality": 0.8})[
        "passed"
    ]
    assert not validate_predeployment(report, maximum={"quality": 0.7})["passed"]

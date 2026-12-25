"""Run benchmark campaigns that can resume, and compare their reports."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, cast

from aware.evaluation import CasePair, EvaluationCase, EvaluationResult
from aware.evaluation import metric_delta as metric_delta
from aware.execution import digest
from aware.storage import BenchmarkStore, CampaignRecord, JsonCodec, OutputArchive, WorkflowCodec


@dataclass(frozen=True)
class BenchmarkReport:
    """The results and the metrics of a campaign.

    Attributes:
        campaign_id: Identifier of the campaign.
        dataset_id: Name and version of the dataset.
        case_fingerprint: SHA-256 of the cases.
        workflow_id: Name and version of the evaluated workflow.
        evaluator_id: Name and version of the evaluator.
        configuration_ids: SHA-256 of each configuration, by configuration name.
        cases: The evaluated cases.
        results: One result per case, by configuration name.
        metrics: The aggregated metrics, by configuration name.
    """

    campaign_id: str
    dataset_id: str
    case_fingerprint: str
    workflow_id: str
    evaluator_id: str
    configuration_ids: Mapping[str, str]
    cases: tuple[EvaluationCase, ...]
    results: Mapping[str, tuple[EvaluationResult, ...]]
    metrics: Mapping[str, Mapping[str, object]]
    repetition: str = "1"


def paired_comparison(
    report: BenchmarkReport,
    left: str,
    right: str,
    *,
    compare: Callable[[Sequence[CasePair]], Mapping[str, object]],
) -> Mapping[str, object]:
    """Compare two configurations of a report, case by case.

    Args:
        report: The report that holds both configurations.
        left: Name of the reference configuration.
        right: Name of the configuration to compare with it.
        compare: Receives each case with its left and right results. `binary_comparison`
            and `identifier_set_comparison` are two such functions.

    Returns:
        The value that `compare` returns.

    Raises:
        ValueError: If a configuration is missing, or does not cover each case once.
    """
    if left not in report.results or right not in report.results:
        raise ValueError("comparison configurations are missing")
    cases = {case.case_id: case for case in report.cases}
    if len(cases) != len(report.cases):
        raise ValueError("comparison cases require unique identities")
    left_rows = {row.case_id: row for row in report.results[left]}
    right_rows = {row.case_id: row for row in report.results[right]}
    for name, rows in ((left, left_rows), (right, right_rows)):
        if len(rows) != len(report.results[name]) or rows.keys() != cases.keys():
            raise ValueError("comparison results must cover each case exactly once")
    return compare(tuple((case, left_rows[key], right_rows[key]) for key, case in cases.items()))


def compare_baseline(
    candidate: BenchmarkReport, baseline: BenchmarkReport, *, metrics: Sequence[str]
) -> dict[str, object]:
    """Subtract the metrics of a baseline report from those of a candidate.

    Args:
        candidate: The report to assess.
        baseline: The report to compare it with.
        metrics: Names of the metrics to compare.

    Returns:
        The differences by metric name, for each configuration that both reports name. A
        difference is None if either value is missing.

    Raises:
        ValueError: If the reports differ in dataset, cases, workflow or evaluator, or have
            no configuration name in common.
    """
    identity = ("dataset_id", "case_fingerprint", "workflow_id", "evaluator_id")
    if any(getattr(candidate, field) != getattr(baseline, field) for field in identity):
        raise ValueError("baseline uses an incompatible dataset, workflow, or evaluator")
    shared = sorted(candidate.metrics.keys() & baseline.metrics.keys())
    if not shared:
        raise ValueError("baseline and candidate have no shared configurations")
    return {
        config: {
            metric: metric_delta(
                cast("float | None", baseline.metrics[config].get(metric)),
                cast("float | None", candidate.metrics[config].get(metric)),
            )
            for metric in metrics
        }
        for config in shared
    }


def _meets(value: object, limit: float, *, at_least: bool) -> bool:
    if type(value) not in (int, float):
        return False
    number = cast(float, value)
    return math.isfinite(number) and (number >= limit if at_least else number <= limit)


def validate_predeployment(
    report: BenchmarkReport,
    *,
    minimum: Mapping[str, float] | None = None,
    maximum: Mapping[str, float] | None = None,
) -> dict[str, object]:
    """Check the metrics of every configuration against fixed limits.

    Args:
        report: The report to check.
        minimum: Lowest accepted value of each metric.
        maximum: Highest accepted value of each metric.

    Returns:
        The verdict of each configuration under `configurations`, and under `passed`
        whether they all passed. A missing or non-numeric metric fails.

    Raises:
        ValueError: If there is no limit, or if one is not a finite number.
    """
    lower = dict(minimum or {})
    upper = dict(maximum or {})
    if not lower and not upper:
        raise ValueError("predeployment validation requires an explicit nonempty policy")
    if any(
        not name or type(limit) not in (int, float) or not math.isfinite(limit)
        for bounds in (lower, upper)
        for name, limit in bounds.items()
    ):
        raise ValueError("metric bounds require names and finite numeric limits")
    rows = {}
    for config, metrics in report.metrics.items():
        passed = all(
            _meets(metrics.get(name), limit, at_least=True) for name, limit in lower.items()
        ) and all(_meets(metrics.get(name), limit, at_least=False) for name, limit in upper.items())
        rows[config] = passed
    return {"passed": bool(rows) and all(rows.values()), "configurations": rows}


class BenchmarkRunner:
    """Runs every case under every configuration, and stores each result.

    A case is reserved before it runs. If the process stops before its result is stored,
    the outcome is unknown, and `run` refuses to continue until `resolve_uncertain`
    settles it.

    Args:
        store: Where to keep the reservations and the results.
        dataset_id: Name and version of the dataset.
        workflow_id: Name and version of the evaluated workflow.
        evaluator_id: Name and version of the evaluator.
        execute: Runs the workflow, given a configuration and the input of a case.
        evaluate: Turns a case and its output into a result.
        aggregate: Computes the metrics of a configuration from the cases and the results.
        codec: Converts the results to text and back. JSON by default.

    Raises:
        ValueError: If an identity is empty.
    """

    def __init__(
        self,
        store: BenchmarkStore,
        *,
        dataset_id: str,
        workflow_id: str,
        evaluator_id: str,
        execute: Callable[[Any, Any], object],
        evaluate: Callable[[EvaluationCase, Any], EvaluationResult],
        aggregate: Callable[
            [Sequence[EvaluationCase], Sequence[EvaluationResult]], Mapping[str, object]
        ],
        codec: WorkflowCodec[Any] | None = None,
    ):
        if not all((dataset_id, workflow_id, evaluator_id)):
            raise ValueError("dataset, workflow, and evaluator identities are required")
        self.store = store
        self.outputs: OutputArchive | None = getattr(store, "outputs", None)
        self.dataset_id = dataset_id
        self.workflow_id = workflow_id
        self.evaluator_id = evaluator_id
        self.execute = execute
        self.evaluate = evaluate
        self.codec = codec or JsonCodec()
        self.aggregate = aggregate

    @staticmethod
    def _trial(campaign_id: str, repetition: str) -> str:
        if not repetition.strip() or not campaign_id or campaign_id.startswith("aware:trial:"):
            raise ValueError("Expected campaign and repetition identities")
        return (
            campaign_id if repetition == "1" else "aware:trial:" + digest([campaign_id, repetition])
        )

    def resolve_uncertain(
        self,
        campaign_id: str,
        configuration: str,
        case_id: str,
        *,
        result: EvaluationResult | None = None,
        retry: bool = False,
        repetition: str = "1",
    ) -> None:
        """Settle a case whose execution was interrupted.

        Args:
            campaign_id: Identifier of the campaign.
            configuration: Name of the configuration.
            case_id: Identifier of the case.
            result: The verified result, if the case did complete.
            retry: Whether to run the case again. Provide either this or `result`.
            repetition: Identifier of the trial. "1" is the first trial.

        Raises:
            ValueError: If the answer is missing, ambiguous or about another case, or if the
                outcome of the case is known.
        """
        if (result is None) == (not retry):
            raise ValueError("provide either a verified result or an explicit retry")
        if result is not None and result.case_id != case_id:
            raise ValueError("resolved result must have the same case identity")
        self.store.resolve(
            self._trial(campaign_id, repetition),
            configuration,
            case_id,
            result=self.codec.encode(asdict(result)) if result is not None else None,
        )

    def run(
        self,
        campaign_id: str,
        cases: Sequence[EvaluationCase],
        configurations: Mapping[str, object],
        *,
        repetition: str = "1",
    ) -> BenchmarkReport:
        """Run a campaign, or resume it where it stopped.

        A case whose execution or evaluation raises an exception is recorded as "failed".

        Args:
            campaign_id: Identifier of the campaign.
            cases: The cases, each with its own identifier.
            configurations: The configurations to run, by name. The codec must be able to
                encode them.
            repetition: Identifier of the trial. "1" is the first trial.

        Returns:
            The report, including the results stored by earlier calls.

        Raises:
            ValueError: If the arguments are invalid, or if the stored campaign has other
                cases, identities or configurations.
            RuntimeError: If an interrupted case awaits `resolve_uncertain`.
        """
        return self._report(campaign_id, cases, configurations, repetition, False)

    def reevaluate(
        self,
        campaign_id: str,
        cases: Sequence[EvaluationCase],
        configurations: Mapping[str, object],
        *,
        repetition: str = "1",
    ) -> BenchmarkReport:
        """Score previously saved outputs without reserving or executing a case."""
        if self.outputs is None:
            raise ValueError("The store has no independent output archive")
        return self._report(campaign_id, cases, configurations, repetition, True)

    def _report(
        self,
        campaign_id: str,
        cases: Sequence[EvaluationCase],
        configurations: Mapping[str, object],
        repetition: str,
        offline: bool,
    ) -> BenchmarkReport:
        trial = self._trial(campaign_id, repetition)
        cases = tuple(cases)
        if (
            not campaign_id
            or not configurations
            or len({case.case_id for case in cases}) != len(cases)
        ):
            raise ValueError("campaign requires an identity, configurations, and unique cases")
        case_fingerprint = hashlib.sha256(
            self.codec.encode(
                [
                    [case.case_id, case.input, case.reference_available, case.reference]
                    for case in cases
                ]
            ).encode()
        ).hexdigest()
        configuration_ids = {
            name: hashlib.sha256(self.codec.encode(value).encode()).hexdigest()
            for name, value in configurations.items()
        }
        configuration_json = json.dumps(configuration_ids, sort_keys=True)
        if not offline:
            self.store.register(
                CampaignRecord(
                    trial,
                    self.dataset_id,
                    case_fingerprint,
                    self.workflow_id,
                    self.evaluator_id,
                    configuration_json,
                )
            )
        results = {}
        for name, configuration in configurations.items():
            rows = []
            for case in cases:
                key = (trial, name, case.case_id)
                identity = digest(
                    [
                        self.dataset_id,
                        self.workflow_id,
                        configuration_ids[name],
                        self.codec.encode(case.input),
                    ]
                )
                stored = None if offline else self.store.reserve(*key)
                if stored and stored.status == "completed":
                    row = EvaluationResult(**self.codec.decode(cast(str, stored.result)))
                    rows.append(row)
                    continue
                saved = self.outputs.load(key, identity) if self.outputs else None
                if saved is not None:
                    output = self.codec.decode(saved)
                elif not stored:
                    if self.outputs and self.outputs.failed(key, identity):
                        rows.append(EvaluationResult(case.case_id, "failed"))
                        continue
                    raise ValueError(f"No saved output for {key}")
                elif not stored.claimed:
                    raise RuntimeError(
                        f"uncertain benchmark execution: {trial}/{name}/{case.case_id}"
                    )
                else:
                    try:
                        output = self.execute(configuration, case.input)
                    except Exception:
                        if self.outputs:
                            self.outputs.save_failure(key, identity)
                        row = EvaluationResult(case.case_id, "failed")
                        self.store.record_result(*key, self.codec.encode(asdict(row)))
                        rows.append(row)
                        continue
                    if self.outputs:
                        self.outputs.save(key, identity, self.codec.encode(output))
                try:
                    row = self.evaluate(case, output)
                except Exception:
                    row = EvaluationResult(case.case_id, "failed")
                    if self.outputs:
                        rows.append(row)
                        continue
                if row.case_id != case.case_id:
                    raise ValueError("evaluator changed the case identity")
                encoded = self.codec.encode(asdict(row))
                if self.outputs:
                    self.outputs.score(key, self.evaluator_id, case_fingerprint, encoded)
                if not offline:
                    self.store.record_result(*key, encoded)
                rows.append(row)
            results[name] = tuple(rows)
        metrics = {name: self.aggregate(cases, rows) for name, rows in results.items()}
        return BenchmarkReport(
            campaign_id,
            self.dataset_id,
            case_fingerprint,
            self.workflow_id,
            self.evaluator_id,
            configuration_ids,
            cases,
            results,
            metrics,
            repetition,
        )

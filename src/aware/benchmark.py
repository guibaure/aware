from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, cast

from aware.evaluation import CasePair, EvaluationCase, EvaluationResult
from aware.evaluation import metric_delta as metric_delta
from aware.storage import BenchmarkStore, CampaignRecord, JsonCodec, WorkflowCodec


@dataclass(frozen=True)
class BenchmarkReport:
    campaign_id: str
    dataset_id: str
    case_fingerprint: str
    workflow_id: str
    evaluator_id: str
    configuration_ids: Mapping[str, str]
    cases: tuple[EvaluationCase, ...]
    results: Mapping[str, tuple[EvaluationResult, ...]]
    metrics: Mapping[str, Mapping[str, object]]


def paired_comparison(
    report: BenchmarkReport,
    left: str,
    right: str,
    *,
    compare: Callable[[Sequence[CasePair]], Mapping[str, object]],
) -> Mapping[str, object]:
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
        self.dataset_id = dataset_id
        self.workflow_id = workflow_id
        self.evaluator_id = evaluator_id
        self.execute = execute
        self.evaluate = evaluate
        self.codec = codec or JsonCodec()
        self.aggregate = aggregate

    def resolve_uncertain(
        self,
        campaign_id: str,
        configuration: str,
        case_id: str,
        *,
        result: EvaluationResult | None = None,
        retry: bool = False,
    ) -> None:
        if (result is None) == (not retry):
            raise ValueError("provide either a verified result or an explicit retry")
        if result is not None and result.case_id != case_id:
            raise ValueError("resolved result must have the same case identity")
        self.store.resolve(
            campaign_id,
            configuration,
            case_id,
            result=self.codec.encode(asdict(result)) if result is not None else None,
        )

    def run(
        self,
        campaign_id: str,
        cases: Sequence[EvaluationCase],
        configurations: Mapping[str, object],
    ) -> BenchmarkReport:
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
        self.store.register(
            CampaignRecord(
                campaign_id,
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
                stored = self.store.reserve(campaign_id, name, case.case_id)
                if not stored.claimed:
                    if stored.status != "completed":
                        raise RuntimeError(
                            f"uncertain benchmark execution: {campaign_id}/{name}/{case.case_id}"
                        )
                    payload = self.codec.decode(cast(str, stored.result))
                    row = EvaluationResult(**payload)
                else:
                    try:
                        output = self.execute(configuration, case.input)
                        row = self.evaluate(case, output)
                    except Exception:
                        row = EvaluationResult(case.case_id, "failed")
                    if row.case_id != case.case_id:
                        raise ValueError("evaluator changed the case identity")
                    self.store.record_result(
                        campaign_id, name, case.case_id, self.codec.encode(asdict(row))
                    )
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
        )

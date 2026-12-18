"""Casting example with an injected photo and text predictor."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

from aware.benchmark import BenchmarkReport, BenchmarkRunner
from aware.evaluation import EvaluationCase, EvaluationResult, binary_metrics
from aware.storage import SQLiteBenchmarkStore


@dataclass(frozen=True)
class CastingBrief:
    requirements: str
    preferences: str = ""


@dataclass(frozen=True)
class CastingProfile:
    photo_references: tuple[str, ...] = ()
    text: str = ""


@dataclass(frozen=True)
class CastingConfig:
    threshold: float = 0.7


def assess_casting(
    brief: CastingBrief,
    profile: CastingProfile,
    predict_requirements: Callable[[str, tuple[str, ...], str], float],
    *,
    config: CastingConfig | None = None,
    preference_bonus: Callable[[str, CastingProfile], float] | None = None,
) -> dict[str, object]:
    """The predictor receives the free-form requirements and available profile evidence."""
    config = config or CastingConfig()
    if not 0 <= config.threshold <= 1:
        raise ValueError("casting threshold must be between zero and one")
    core = predict_requirements(brief.requirements, profile.photo_references, profile.text)
    if not 0 <= core <= 1:
        raise ValueError("predictor probability must be between zero and one")
    bonus = preference_bonus(brief.preferences, profile) if preference_bonus else 0.0
    if not 0 <= bonus <= 1:
        raise ValueError("preference bonus must be between zero and one")
    probability = min(1.0, core + bonus)
    return {
        "decision": "oui" if probability >= config.threshold else "non",
        "probability": probability,
    }


def director_case(
    case_id: str, brief: CastingBrief, profile: CastingProfile, director_label: bool | None
) -> EvaluationCase:
    return EvaluationCase(
        case_id,
        {"brief": asdict(brief), "profile": asdict(profile)},
        director_label,
        reference_available=director_label is not None,
    )


def evaluate_director_label(case: EvaluationCase, output: dict[str, object]) -> EvaluationResult:
    return EvaluationResult(
        case.case_id, "completed", output["decision"] == "oui", cast(float, output["probability"])
    )


def run_campaign(
    path: str | Path,
    campaign_id: str,
    cases: tuple[EvaluationCase, ...],
    predict_requirements: Callable[[str, tuple[str, ...], str], float],
) -> BenchmarkReport:
    def execute(config: dict[str, float], value: dict[str, Any]) -> dict[str, object]:
        return assess_casting(
            CastingBrief(**value["brief"]),
            CastingProfile(**value["profile"]),
            predict_requirements,
            config=CastingConfig(**config),
        )

    return BenchmarkRunner(
        SQLiteBenchmarkStore(path),
        dataset_id="director-labels-v1",
        workflow_id="casting-example-v1",
        evaluator_id="director-binary-v1",
        execute=execute,
        evaluate=evaluate_director_label,
        aggregate=binary_metrics,
    ).run(campaign_id, cases, {"fixed-threshold": {"threshold": 0.7}})

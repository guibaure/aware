"""Evaluation cases, their results and the metrics computed from them."""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, cast

from aware.execution import digest, encode

if TYPE_CHECKING:
    from aware.storage import OutputArchive


@dataclass(frozen=True)
class EvaluationCase:
    """An input to evaluate, with the expected answer if it is known.

    Attributes:
        case_id: Identifier, unique within the case set.
        input: Value to give to the workflow.
        reference: The expected answer.
        reference_available: Whether the expected answer is known. An unlabelled case is
            unknown, not negative.
    """

    case_id: str
    input: object
    reference: object = None
    reference_available: bool = False

    def __post_init__(self) -> None:
        if not self.case_id:
            raise ValueError("evaluation case requires an identity")


@dataclass(frozen=True)
class EvaluationResult:
    """The outcome of one case.

    Attributes:
        case_id: Identifier of the case.
        status: "completed", "abstained", "rejected", "empty" or "failed".
        prediction: The answer to compare with the reference.
        probability: Estimated probability that a boolean reference is true.
        metrics: Values measured on this case, by metric name.
    """

    case_id: str
    status: str
    prediction: object = None
    probability: float | None = None
    metrics: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status not in {"completed", "abstained", "rejected", "empty", "failed"}:
            raise ValueError("unknown evaluation status")
        if self.probability is not None and (
            not isinstance(self.probability, (int, float))
            or not math.isfinite(self.probability)
            or not 0 <= self.probability <= 1
        ):
            raise ValueError("probability must be between zero and one")
        if any(not math.isfinite(value) for value in self.metrics.values()):
            raise ValueError("evaluation metrics must be finite")


def ratio(numerator: int | float, denominator: int | float) -> float | None:
    """Divide two numbers. A zero denominator gives None."""
    return numerator / denominator if denominator else None


def binary_metrics(
    cases: Sequence[EvaluationCase], results: Sequence[EvaluationResult]
) -> dict[str, int | float | None]:
    """Count the outcomes and score boolean predictions.

    Precision, recall, accuracy and the Brier score cover the completed cases that have a
    reference. A score is None when its denominator is zero.

    Args:
        cases: The cases. Available references must be boolean.
        results: One result per case.

    Returns:
        The counts, the denominators and the scores, by name.

    Raises:
        ValueError: If the results do not cover each case once, or if a reference or a
            completed prediction is not boolean.
    """
    references = {case.case_id: case for case in cases}
    if len(references) != len(cases) or len({row.case_id for row in results}) != len(results):
        raise ValueError("evaluation cases and results require unique identities")
    if set(references) != {row.case_id for row in results}:
        raise ValueError("evaluation results must cover the complete case set")
    counts = dict.fromkeys(("completed", "abstained", "rejected", "empty", "failed"), 0)
    labelled = tp = fp = fn = tn = probability_count = 0
    brier_sum = 0.0
    for result in results:
        case = references[result.case_id]
        counts[result.status] += 1
        if not case.reference_available:
            continue
        if type(case.reference) is not bool:
            raise ValueError("binary references must be boolean when available")
        labelled += 1
        if result.status != "completed":
            continue
        if type(result.prediction) is not bool:
            raise ValueError("completed binary predictions must be boolean")
        tp += int(case.reference and result.prediction)
        fp += int(not case.reference and result.prediction)
        fn += int(case.reference and not result.prediction)
        tn += int(not case.reference and not result.prediction)
        if result.probability is not None:
            probability_count += 1
            brier_sum += (result.probability - int(case.reference)) ** 2
    evaluated = tp + fp + fn + tn
    return {
        "cases": len(cases),
        "reference_available": labelled,
        "reference_missing": len(cases) - labelled,
        "completed": counts["completed"],
        "abstained": counts["abstained"],
        "rejected": counts["rejected"],
        "empty": counts["empty"],
        "failed": counts["failed"],
        "evaluated_with_reference": evaluated,
        "coverage": ratio(evaluated, labelled),
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "precision_denominator": tp + fp,
        "recall_denominator": tp + fn,
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "accuracy": ratio(tp + tn, evaluated),
        "brier_denominator": probability_count,
        "brier_score": ratio(brier_sum, probability_count),
    }


def state_metrics(
    cases: Sequence[EvaluationCase], results: Sequence[EvaluationResult]
) -> dict[str, int | float | None]:
    """Count the outcomes and average the metrics that the results carry.

    Args:
        cases: The cases.
        results: One result per case.

    Returns:
        The number of cases in each status and the share of labelled cases that completed.
        Each metric adds its mean and `<name>_denominator`, the number of results with it.

    Raises:
        ValueError: If the results do not cover each case once.
    """
    by_case = {row.case_id: row for row in results}
    if len(by_case) != len(results) or set(by_case) != {case.case_id for case in cases}:
        raise ValueError("state results must cover each case exactly once")
    reference_available = sum(case.reference_available for case in cases)
    metrics: dict[str, int | float | None] = {
        "cases": len(cases),
        "reference_available": reference_available,
        "reference_missing": sum(not case.reference_available for case in cases),
    }
    for status in ("completed", "abstained", "rejected", "empty", "failed"):
        metrics[status] = sum(row.status == status for row in results)
    metrics["coverage"] = ratio(
        sum(
            by_case[case.case_id].status == "completed"
            for case in cases
            if case.reference_available
        ),
        reference_available,
    )
    names = {name for row in results for name in row.metrics}
    for name in names:
        values = [row.metrics[name] for row in results if name in row.metrics]
        metrics[f"{name}_denominator"] = len(values)
        metrics[name] = statistics.mean(values)
    return metrics


CasePair = tuple[EvaluationCase, EvaluationResult, EvaluationResult]


def metric_delta(baseline: float | None, candidate: float | None) -> float | None:
    """Subtract the baseline from the candidate. A missing value gives None."""
    return None if baseline is None or candidate is None else candidate - baseline


def _evaluable_pairs(pairs: Sequence[CasePair]) -> list[CasePair]:
    return [
        (case, left, right)
        for case, left, right in pairs
        if case.reference_available and left.status == right.status == "completed"
    ]


def binary_comparison(pairs: Sequence[CasePair]) -> dict[str, object]:
    """Compare completed boolean predictions on cases with an available reference."""
    paired = _evaluable_pairs(pairs)
    if not paired:
        return {
            "paired_cases": 0,
            "precision_difference": None,
            "recall_difference": None,
            "accuracy_difference": None,
            "brier_difference": None,
        }
    if any(type(case.reference) is not bool for case, _, _ in paired):
        raise ValueError("paired binary comparison requires boolean references")
    if any(type(a.prediction) is not bool or type(b.prediction) is not bool for _, a, b in paired):
        raise ValueError("paired binary comparison requires boolean predictions")
    left_correct = sum(a.prediction == case.reference for case, a, _ in paired)
    right_correct = sum(b.prediction == case.reference for case, _, b in paired)
    probabilities = [
        (int(cast(bool, case.reference)), a.probability, b.probability)
        for case, a, b in paired
        if a.probability is not None and b.probability is not None
    ]
    brier_change = ratio(
        sum((right - label) ** 2 - (left - label) ** 2 for label, left, right in probabilities),
        len(probabilities),
    )
    return {
        "paired_cases": len(paired),
        "probability_pairs": len(probabilities),
        "accuracy_difference": ratio(right_correct - left_correct, len(paired)),
        "brier_difference": brier_change,
    }


def identifier_set_comparison(pairs: Sequence[CasePair]) -> dict[str, object]:
    """Compare micro precision and recall for completed sets of string identifiers."""
    paired = _evaluable_pairs(pairs)
    if not paired:
        return {
            "paired_cases": 0,
            "precision_difference": None,
            "recall_difference": None,
            "accuracy_difference": None,
            "brier_difference": None,
        }
    if not all(
        isinstance(case.reference, (list, tuple, set, frozenset))
        and isinstance(a.prediction, (list, tuple, set, frozenset))
        and isinstance(b.prediction, (list, tuple, set, frozenset))
        for case, a, b in paired
    ):
        raise ValueError("paired comparison requires identifier-set labels")
    totals = {
        "left": {"expected": 0, "proposed": 0, "correct": 0},
        "right": {"expected": 0, "proposed": 0, "correct": 0},
    }
    for case, a, b in paired:
        reference = set(cast("Iterable[object]", case.reference))
        if any(not isinstance(value, str) or not value for value in reference):
            raise ValueError("paired identifier labels must be nonempty strings")
        for side, row in (("left", a), ("right", b)):
            prediction = set(cast("Iterable[object]", row.prediction))
            if any(not isinstance(value, str) or not value for value in prediction):
                raise ValueError("paired identifier predictions must be nonempty strings")
            totals[side]["expected"] += len(reference)
            totals[side]["proposed"] += len(prediction)
            totals[side]["correct"] += len(reference & prediction)
    before, after = totals["left"], totals["right"]
    return {
        "paired_cases": len(paired),
        "left": before,
        "right": after,
        "precision_difference": metric_delta(
            ratio(before["correct"], before["proposed"]),
            ratio(after["correct"], after["proposed"]),
        ),
        "recall_difference": metric_delta(
            ratio(before["correct"], before["expected"]),
            ratio(after["correct"], after["expected"]),
        ),
    }


def _check_ranking(ranked: Sequence[str], reference: AbstractSet[str] | None, k: int) -> None:
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    if (
        isinstance(ranked, (str, bytes))
        or len(set(ranked)) != len(ranked)
        or (reference is not None and not isinstance(reference, AbstractSet))
    ):
        raise ValueError("Expected distinct ranked IDs and a reference set")
    if any(not isinstance(x, str) or not x.strip() for x in (*ranked, *(reference or ()))):
        raise ValueError("Invalid identifier")


def precision_at_k(
    ranked: Sequence[str], reference: AbstractSet[str] | None, k: int
) -> float | None:
    """Fraction of the first k positions that hold a reference ID, if the reference is known.

    An empty position counts as wrong, so a ranking shorter than k cannot reach 1.
    """
    _check_ranking(ranked, reference, k)
    return None if reference is None else len(set(ranked[:k]) & reference) / k


def recall_at_k(ranked: Sequence[str], reference: AbstractSet[str] | None, k: int) -> float | None:
    """Fraction of reference IDs found in the first k positions, if defined."""
    _check_ranking(ranked, reference, k)
    return len(set(ranked[:k]) & reference) / len(reference) if reference else None


def precision_ceiling_at_k(
    pool: Sequence[str], reference: AbstractSet[str] | None, k: int
) -> float | None:
    """Return the highest precision at k achievable by reordering a fixed pool.

    Only evaluation may use the reference set. The ceiling is undefined for unlabelled cases.
    """
    _check_ranking(pool, reference, k)
    return None if reference is None else min(k, len(set(pool) & reference)) / k


def ranking_result(
    case_id: str,
    ranked: Sequence[str],
    reference: AbstractSet[str] | None,
    *,
    cutoffs: Sequence[int] = (1, 5, 10),
) -> EvaluationResult:
    """Score one ranking for a benchmark or a paired comparison.

    Args:
        case_id: Stable identifier of the query.
        ranked: Distinct record IDs, best first.
        reference: Known relevant IDs or None for an unlabelled query.
        cutoffs: Distinct positive ranks to measure.

    Returns:
        A completed or empty result. Undefined metrics are omitted.
    """
    if not cutoffs or len(set(cutoffs)) != len(cutoffs):
        raise ValueError("Provide distinct positive cutoffs")
    metrics = {}
    for k in cutoffs:
        precision = precision_at_k(ranked, reference, k)
        recall = recall_at_k(ranked, reference, k)
        if precision is not None:
            metrics[f"P@{k}"] = precision
        if recall is not None:
            metrics[f"R@{k}"] = recall
    return EvaluationResult(
        case_id, "completed" if ranked else "empty", list(ranked), metrics=metrics
    )


def ranking_metrics(
    rankings: Mapping[str, Sequence[str]],
    references: Mapping[str, AbstractSet[str] | None],
    *,
    cutoffs: Sequence[int] = (1, 5, 10),
) -> dict[str, float | int | None]:
    """Average precision and recall across queries with defined scores.

    Args:
        rankings: Ordered IDs for each query. An empty ranking still counts.
        references: Relevant IDs for exactly the same queries. Use None for unlabelled cases.
        cutoffs: Distinct positive ranks to measure.

    Returns:
        Means, denominators, coverage and case counts. Undefined means are None.

    Raises:
        ValueError: If there are no cases, the case sets differ or a ranking is invalid.
    """
    if not rankings or rankings.keys() != references.keys():
        raise ValueError("Rankings and references must cover the same non-empty set of queries")
    cases = [EvaluationCase(q, None, ids, ids is not None) for q, ids in references.items()]
    rows = [ranking_result(q, ids, references[q], cutoffs=cutoffs) for q, ids in rankings.items()]
    summary = state_metrics(cases, rows)
    for k in cutoffs:
        for name in (f"P@{k}", f"R@{k}"):
            summary.setdefault(name, None)
            summary.setdefault(f"{name}_denominator", 0)
    return summary


def score_saved_ranking(
    archive: OutputArchive,
    key: tuple[str, str, str],
    identity: str,
    ranked: Sequence[str],
    reference: AbstractSet[str] | None,
    *,
    evaluator: str,
    cutoffs: Sequence[int] = (1, 5, 10),
) -> EvaluationResult:
    """Save an ordered output before attaching a score and reference fingerprint."""
    archive.save(key, identity, encode(list(ranked)))
    result = ranking_result(key[2], ranked, reference, cutoffs=cutoffs)
    archive.score(
        key,
        evaluator,
        digest([sorted(reference) if reference is not None else None, cutoffs]),
        encode(asdict(result)),
    )
    return result

"""Ordered evidence for every filtering decision."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

from aware.matching.contracts import CandidateBatch, Decision
from aware.matching.transitions import DecisionRequiredError
from aware.matching.workflow import MatchContext, MatchStage


@dataclass(frozen=True)
class FilterResult:
    """A complete, ordered decision log."""

    decisions: tuple[Decision, ...]

    def apply(self, batch: CandidateBatch, *, indeterminate: str) -> CandidateBatch:
        """Select candidates, and add these decisions to those of earlier filters."""
        if indeterminate not in ("retain", "exclude", "pause"):
            raise ValueError("Declare indeterminate policy")
        if tuple(d.identity for d in self.decisions) != batch.identities:
            raise ValueError("Incomplete or reordered decisions")
        kept = []
        for item, d in zip(batch.candidates, self.decisions, strict=True):
            if (
                not d.rule
                or not d.reason
                or d.verdict not in ("retained", "excluded", "indeterminate")
            ):
                raise ValueError("Invalid decision")
            if d.verdict == "indeterminate" and indeterminate == "pause":
                raise DecisionRequiredError(f"{d.rule}: {d.identity}")
            if d.verdict == "retained" or (
                d.verdict == "indeterminate" and indeterminate == "retain"
            ):
                kept.append(item)
        return replace(batch, candidates=tuple(kept)).with_decisions(
            (*batch.decisions, *self.decisions)
        )


def filter_stage(
    decide: Callable[[MatchContext], FilterResult], *, indeterminate: str
) -> MatchStage:
    """Apply a complete decision log to the current ranking."""
    return lambda ctx: decide(ctx).apply(ctx.current, indeterminate=indeterminate)


class RepresentationUnavailableError(ValueError):
    """The selected method cannot operate on this record."""


def require_representation(record: Mapping[str, object], name: str) -> object:
    """Distinguish missing data from a successful empty extraction."""
    if name not in record or record[name] is None:
        raise RepresentationUnavailableError(name)
    return record[name]

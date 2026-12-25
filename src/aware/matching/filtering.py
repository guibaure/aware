"""Ordered evidence for every filtering decision."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from aware.matching.contracts import CandidateBatch
from aware.matching.workflow import MatchContext, MatchStage


@dataclass(frozen=True)
class Decision:
    """Record the original ID, rule, rationale and supporting references."""

    identity: str
    verdict: str
    rule: str
    reason: str
    evidence: tuple[str, ...] = ()


@dataclass(frozen=True)
class FilterResult:
    """A complete, ordered decision log."""

    decisions: tuple[Decision, ...]

    def apply(self, batch: CandidateBatch, *, indeterminate: str) -> CandidateBatch:
        """Select candidates and preserve their scores and decision evidence."""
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
                raise RuntimeError("Decision required")
            if d.verdict == "retained" or (
                d.verdict == "indeterminate" and indeterminate == "retain"
            ):
                kept.append(item)
        return CandidateBatch(
            tuple(kept), {**batch.source_provenance, "filter": self.decisions}, batch.snapshots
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

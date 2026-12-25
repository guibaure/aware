"""Types that the stages of a matching pipeline exchange, and their contracts."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from types import MappingProxyType
from typing import Protocol, cast


def _readonly(values: Mapping[str, object] | None = None) -> Mapping[str, object]:
    return MappingProxyType(dict(values or {}))


def _freeze_json(value: object) -> object:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze_json(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_json(item) for item in value)
    return value


@dataclass(frozen=True)
class RepresentationRequirement:
    """A form of the data that a component needs, such as terms or vectors.

    Requirements with equal fields share one identity, so the representation is built once.

    Attributes:
        name: Name of the representation.
        transformation_policy: Name and version of the transformation that produces it.
        model_identity: Name and version of the model that produces it, if any.
        parameters: Settings of the transformation, limited to JSON values.

    Raises:
        ValueError: If the name or the policy is empty, or a parameter has no JSON form.
    """

    name: str
    transformation_policy: str
    model_identity: str = ""
    parameters: Mapping[str, object] = field(default_factory=dict)
    _identity: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.transformation_policy.strip():
            raise ValueError("representation name and transformation policy are required")
        parameters = dict(self.parameters)
        try:
            canonical = json.dumps(
                {
                    "name": self.name,
                    "transformation_policy": self.transformation_policy,
                    "model_identity": self.model_identity,
                    "parameters": parameters,
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("representation parameters must be JSON serializable") from exc
        canonical_parameters = json.loads(canonical)["parameters"]
        object.__setattr__(self, "parameters", _freeze_json(canonical_parameters))
        object.__setattr__(self, "_identity", hashlib.sha256(canonical.encode("utf-8")).hexdigest())

    @property
    def identity(self) -> str:
        """SHA-256 of the fields. Contexts store each representation under it."""
        return self._identity

    def __hash__(self) -> int:
        return hash(self.identity)


@dataclass(frozen=True)
class ComponentRequirements:
    """The representations that a component reads, grouped by the time of their preparation.

    Attributes:
        catalogue: Built once from the catalogue.
        batch_query: Built together for all the queries of a batch.
        query: Built for one query at a time.
    """

    catalogue: tuple[RepresentationRequirement, ...] = ()
    batch_query: tuple[RepresentationRequirement, ...] = ()
    query: tuple[RepresentationRequirement, ...] = ()

    def __post_init__(self) -> None:
        for name in ("catalogue", "batch_query", "query"):
            values = getattr(self, name)
            unique = {value.identity: value for value in values}
            object.__setattr__(self, name, tuple(unique[key] for key in sorted(unique)))

    @classmethod
    def union(cls, requirements: Sequence[ComponentRequirements]) -> ComponentRequirements:
        """Combine the requirements of several components, without duplicates."""
        return cls(
            catalogue=tuple(item for part in requirements for item in part.catalogue),
            batch_query=tuple(item for part in requirements for item in part.batch_query),
            query=tuple(item for part in requirements for item in part.query),
        )


@dataclass(frozen=True)
class PreparationProvenance:
    """How a context was prepared.

    Attributes:
        lifecycle: "catalogue", "batch" or "query".
        input_identity: Identity of the prepared input, if a builder reports one.
        representation_identities: Identities of the representations, in build order.
        cache_provenance: What each builder reports about its cache, by representation
            identity.

    Raises:
        ValueError: If the lifecycle is unknown.
    """

    lifecycle: str
    input_identity: str = ""
    representation_identities: tuple[str, ...] = ()
    cache_provenance: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.lifecycle not in {"catalogue", "batch", "query"}:
            raise ValueError("preparation lifecycle must be catalogue, batch, or query")
        object.__setattr__(self, "representation_identities", tuple(self.representation_identities))
        object.__setattr__(self, "cache_provenance", _readonly(self.cache_provenance))


@dataclass(frozen=True)
class PreparedCatalogueContext:
    """A catalogue, with the representations that the components require.

    Attributes:
        source: The catalogue as the caller supplied it.
        records: The records, by identifier.
        representations: The prepared values, by requirement identity.
        provenance: How the context was prepared.
    """

    source: object
    records: Mapping[str, object]
    representations: Mapping[str, object] = field(default_factory=dict)
    provenance: PreparationProvenance = field(
        default_factory=lambda: PreparationProvenance("catalogue")
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "records", _readonly(self.records))
        object.__setattr__(self, "representations", _readonly(self.representations))

    def representation(self, requirement: RepresentationRequirement) -> object:
        """Return the prepared value for a requirement.

        Raises:
            ValueError: If preparation did not build it.
        """
        try:
            return self.representations[requirement.identity]
        except KeyError as exc:
            raise ValueError(
                f"missing prepared catalogue representation: {requirement.name}"
            ) from exc


@dataclass(frozen=True)
class PreparedQueryContext:
    """A query, with the representations that the components require.

    Attributes:
        query_id: Identifier of the query.
        source: The query, or the part of it that preparation exposes.
        representations: The prepared values, by requirement identity.
        provenance: How the context was prepared.

    Raises:
        ValueError: If the identifier is empty or is not a string.
    """

    query_id: str
    source: object
    representations: Mapping[str, object] = field(default_factory=dict)
    provenance: PreparationProvenance = field(
        default_factory=lambda: PreparationProvenance("query")
    )

    def __post_init__(self) -> None:
        if not isinstance(self.query_id, str) or not self.query_id.strip():
            raise ValueError("prepared query requires a query identifier")
        object.__setattr__(self, "representations", _readonly(self.representations))

    def representation(self, requirement: RepresentationRequirement) -> object:
        """Return the prepared value for a requirement.

        Raises:
            ValueError: If preparation did not build it.
        """
        try:
            return self.representations[requirement.identity]
        except KeyError as exc:
            raise ValueError(f"missing prepared query representation: {requirement.name}") from exc


@dataclass(frozen=True)
class Candidate:
    """A catalogue record proposed for a query.

    Attributes:
        catalogue_id: Identifier of the record.
        scores: Scores by name. Two stages may use different scales.
        evidence: Items that support the proposal.
        source_provenance: Where the candidate comes from.

    Raises:
        ValueError: If the identifier is empty, or a score is not a finite number.
    """

    catalogue_id: str
    scores: Mapping[str, float] = field(default_factory=dict)
    evidence: tuple[object, ...] = ()
    source_provenance: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.catalogue_id:
            raise ValueError("candidate catalogue identity is required")
        scores = dict(self.scores)
        for name, value in scores.items():
            if not name or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("candidate scores require names and finite numeric values")
        object.__setattr__(self, "scores", _readonly(scores))
        object.__setattr__(self, "evidence", tuple(self.evidence))
        object.__setattr__(self, "source_provenance", _readonly(self.source_provenance))


@dataclass(frozen=True)
class Decision:
    """One filtering decision about a candidate.

    Attributes:
        identity: Identifier of the candidate.
        verdict: "retained", "excluded" or "indeterminate".
        rule: The rule applied.
        reason: Why the rule gives this verdict.
        evidence: References that support it. An exclusion requires at least one. Without
            enough evidence, the verdict is "indeterminate".
    """

    identity: str
    verdict: str
    rule: str
    reason: str
    evidence: tuple[str, ...] = ()


@dataclass(frozen=True)
class CandidateBatch:
    """The candidates for one query, best first.

    Attributes:
        candidates: The candidates. A record appears at most once.
        source_provenance: Where the batch comes from.
        snapshots: What each step inside the stage returned.

    Raises:
        ValueError: If a record or a snapshot path appears twice.
    """

    candidates: tuple[Candidate, ...] = ()
    source_provenance: Mapping[str, object] = field(default_factory=dict)
    snapshots: tuple[StageSnapshot, ...] = ()

    def __post_init__(self) -> None:
        candidates = tuple(self.candidates)
        identities = [candidate.catalogue_id for candidate in candidates]
        if len(identities) != len(set(identities)):
            raise ValueError("candidate batch contains duplicate catalogue identities")
        object.__setattr__(self, "candidates", candidates)
        object.__setattr__(self, "source_provenance", _readonly(self.source_provenance))
        snapshots = tuple(self.snapshots)
        if len({snapshot.path for snapshot in snapshots}) != len(snapshots):
            raise ValueError("candidate batch snapshot paths must be unique")
        object.__setattr__(self, "snapshots", snapshots)

    @property
    def identities(self) -> tuple[str, ...]:
        """Identifiers of the candidates, in order."""
        return tuple(candidate.catalogue_id for candidate in self.candidates)

    @property
    def decisions(self) -> tuple[Decision, ...]:
        """The filtering decisions behind this batch, oldest first.

        A stage that builds a new batch gets the log of the earlier filters. If its own log
        starts with the same decisions, they are taken as inherited and listed once.
        """
        log = self.source_provenance.get("filter")
        return tuple(d for d in log if isinstance(d, Decision)) if isinstance(log, tuple) else ()

    def with_decisions(self, decisions: Iterable[Decision]) -> CandidateBatch:
        """Return the same candidates with a filtering log. An empty log changes nothing."""
        log = tuple(decisions)
        if not log:
            return self
        return replace(self, source_provenance={**self.source_provenance, "filter": log})


@dataclass(frozen=True)
class ComponentSelection:
    """A component to build, by its name in the registry.

    Attributes:
        name: Name of the component.
        parameters: Settings passed to its factory.

    Raises:
        ValueError: If the name is empty.
    """

    name: str
    parameters: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("component name is required")
        object.__setattr__(self, "parameters", _readonly(self.parameters))


@dataclass(frozen=True)
class PipelineSpec:
    """The components of a pipeline. A plain name selects a component without parameters.

    Attributes:
        preparation: Builds the representations.
        retriever: Proposes candidates.
        matcher: Accepts or rejects candidates. None skips the stage.
        reranker: Reorders the accepted candidates. None skips the stage.
    """

    preparation: ComponentSelection | str
    retriever: ComponentSelection | str
    matcher: ComponentSelection | str | None = None
    reranker: ComponentSelection | str | None = None

    def __post_init__(self) -> None:
        for name in ("preparation", "retriever", "matcher", "reranker"):
            selection = getattr(self, name)
            if isinstance(selection, str):
                object.__setattr__(self, name, ComponentSelection(selection))


class StageOutcome(StrEnum):
    """How a stage ended for one query.

    Attributes:
        COMPLETED: The stage returned candidates.
        SKIPPED: The stage did not run.
        EMPTY: There was no candidate.
        REJECTED: The matcher refused every candidate.
        ABSTAINED: The reranker declined to choose.
        FAILED: The stage raised or reported an error.
    """

    COMPLETED = "completed"
    SKIPPED = "skipped"
    EMPTY = "empty"
    REJECTED = "rejected"
    ABSTAINED = "abstained"
    FAILED = "failed"


class PipelineOutcome(StrEnum):
    """How a pipeline ended for one query.

    Attributes:
        COMPLETED: Every configured stage succeeded.
        EMPTY_RETRIEVAL: The retriever found no candidate.
        MATCH_REJECTED: The matcher refused every candidate.
        RERANKER_ABSTAINED: The reranker declined to choose.
        EXECUTION_FAILED: A stage failed.
    """

    COMPLETED = "completed"
    EMPTY_RETRIEVAL = "empty_retrieval"
    MATCH_REJECTED = "match_rejected"
    RERANKER_ABSTAINED = "reranker_abstained"
    EXECUTION_FAILED = "execution_failed"


@dataclass(frozen=True)
class StageSnapshot:
    """The candidates that a stage returned, kept to explain a result.

    Attributes:
        path: Dotted path of the stage, such as `retrieval.fusion`.
        outcome: How the stage ended.
        candidate_ids: Identifiers of the candidates, in order. None if the stage was
            skipped or failed.

    Raises:
        ValueError: If the path is malformed, or the identifiers contradict the outcome.
    """

    path: str
    outcome: StageOutcome
    candidate_ids: tuple[str, ...] | None

    def __post_init__(self) -> None:
        if not self.path or any(not part for part in self.path.split(".")):
            raise ValueError("stage snapshot requires a dotted path")
        if self.candidate_ids is not None:
            ids = tuple(self.candidate_ids)
            if not all(isinstance(value, str) and value for value in ids) or len(ids) != len(
                set(ids)
            ):
                raise ValueError("stage snapshot requires distinct non-empty candidate identities")
            object.__setattr__(self, "candidate_ids", ids)
        if (
            self.outcome in {StageOutcome.SKIPPED, StageOutcome.FAILED}
            and self.candidate_ids is not None
        ):
            raise ValueError("skipped and failed stages have unavailable candidate identities")
        if (
            self.outcome not in {StageOutcome.SKIPPED, StageOutcome.FAILED}
            and self.candidate_ids is None
        ):
            raise ValueError(
                "observed stages require candidate identities, including an empty tuple"
            )
        if (
            self.outcome in {StageOutcome.EMPTY, StageOutcome.REJECTED, StageOutcome.ABSTAINED}
            and self.candidate_ids
        ):
            raise ValueError("empty, rejected, and abstained stages cannot contain candidates")


class StageTraceError(ValueError):
    """An error in a stage, with the snapshots of the steps that led to it.

    Attributes:
        snapshots: What each step returned, up to the one that failed.
    """

    def __init__(self, message: str, snapshots: Sequence[StageSnapshot]):
        super().__init__(message)
        self.snapshots = tuple(snapshots)


@dataclass(frozen=True)
class MatchResult:
    """The decision of a matcher.

    Attributes:
        candidates: The accepted candidates, best first.
        outcome: How the stage ended.
        diagnostics: Details for the caller. Snapshots under `stage_snapshots` join those
            of the pipeline.
        elapsed_seconds: Duration of the stage, as measured by the pipeline.
        error: Reason for a failure, or an empty string.

    Raises:
        ValueError: If the duration is negative, or a rejection comes with candidates.
    """

    candidates: CandidateBatch
    outcome: StageOutcome = StageOutcome.COMPLETED
    diagnostics: Mapping[str, object] = field(default_factory=dict)
    elapsed_seconds: float = 0.0
    error: str = ""

    def __post_init__(self) -> None:
        if self.elapsed_seconds < 0:
            raise ValueError("stage duration cannot be negative")
        if self.outcome == StageOutcome.REJECTED and self.candidates.candidates:
            raise ValueError("a rejected match result cannot contain candidates")
        object.__setattr__(self, "diagnostics", _readonly(self.diagnostics))


@dataclass(frozen=True)
class RerankResult:
    """The decision of a reranker.

    Attributes:
        ordered_ids: Identifiers of the candidates, best first. The pipeline appends those
            left out, in their previous order.
        outcome: How the stage ended.
        diagnostics: Details for the caller.
        elapsed_seconds: Duration of the stage, as measured by the pipeline.
        error: Reason for a failure, or an empty string.

    Raises:
        ValueError: If the duration is negative.
    """

    ordered_ids: tuple[str, ...] = ()
    outcome: StageOutcome = StageOutcome.COMPLETED
    diagnostics: Mapping[str, object] = field(default_factory=dict)
    elapsed_seconds: float = 0.0
    error: str = ""

    def __post_init__(self) -> None:
        if self.elapsed_seconds < 0:
            raise ValueError("stage duration cannot be negative")
        object.__setattr__(self, "ordered_ids", tuple(self.ordered_ids))
        object.__setattr__(self, "diagnostics", _readonly(self.diagnostics))


@dataclass(frozen=True, init=False)
class PipelineResult:
    """What a pipeline did for one query.

    Attributes:
        query_id: Identifier of the query.
        retrieval: The candidates that the retriever proposed.
        retrieval_outcome: How retrieval ended.
        matching: The decision of the matcher.
        reranking: The decision of the reranker.
        candidates: The final candidates, best first. After a failure, those of the last
            stage that succeeded.
        outcome: How the pipeline ended.
        diagnostics: Details that the stages reported.
        timings: Duration of each stage in seconds, by stage name.
        failure_stage: Name of the stage that failed, or an empty string.
        error: Reason for the failure, or an empty string.
        stage_snapshots: What each stage returned, with its dotted path.

    Raises:
        ValueError: If the query identifier is empty, a duration is invalid, or two
            snapshots share a path.
    """

    query_id: str
    retrieval: CandidateBatch
    retrieval_outcome: StageOutcome
    matching: MatchResult
    reranking: RerankResult
    candidates: CandidateBatch
    outcome: PipelineOutcome
    diagnostics: Mapping[str, object] = field(default_factory=dict)
    timings: Mapping[str, float] = field(default_factory=dict)
    failure_stage: str = ""
    error: str = ""
    stage_snapshots: tuple[StageSnapshot, ...] = ()

    def __init__(
        self,
        query_id: str,
        retrieval: CandidateBatch | None = None,
        retrieval_outcome: StageOutcome = StageOutcome.SKIPPED,
        matching: MatchResult | None = None,
        reranking: RerankResult | None = None,
        candidates: CandidateBatch | None = None,
        outcome: PipelineOutcome = PipelineOutcome.EXECUTION_FAILED,
        diagnostics: Mapping[str, object] | None = None,
        timings: Mapping[str, float] | None = None,
        failure_stage: str = "",
        error: str = "",
        stage_snapshots: tuple[StageSnapshot, ...] = (),
    ) -> None:
        batch = retrieval if retrieval is not None else CandidateBatch()
        values = {
            "query_id": query_id,
            "retrieval": batch,
            "retrieval_outcome": retrieval_outcome,
            "matching": matching if matching is not None else MatchResult(batch),
            "reranking": reranking if reranking is not None else RerankResult(),
            "candidates": candidates if candidates is not None else batch,
            "outcome": outcome,
            "diagnostics": diagnostics or {},
            "timings": timings or {},
            "failure_stage": failure_stage,
            "error": error,
            "stage_snapshots": stage_snapshots,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        self.__post_init__()

    def __post_init__(self) -> None:
        if not isinstance(self.query_id, str) or not self.query_id.strip():
            raise ValueError("pipeline result requires a query identifier")
        timings = dict(self.timings)
        if any(value < 0 or not math.isfinite(value) for value in timings.values()):
            raise ValueError("pipeline timings must be finite and non-negative")
        object.__setattr__(self, "diagnostics", _readonly(self.diagnostics))
        object.__setattr__(self, "timings", _readonly(timings))
        snapshots = list(
            self.stage_snapshots
            or (
                StageSnapshot(
                    f"retrieval.{snapshot.path}", snapshot.outcome, snapshot.candidate_ids
                )
                for snapshot in self.retrieval.snapshots
            )
        )
        if not any(snapshot.path == "retrieval" for snapshot in snapshots):
            observed = self.failure_stage not in {
                "prepare_catalogue",
                "prepare_batch",
                "prepare_query",
                "retrieval",
            }
            snapshots.append(
                StageSnapshot(
                    "retrieval",
                    self.retrieval_outcome,
                    self.retrieval.identities if observed else None,
                )
            )
        for snapshot in cast(
            "Iterable[object]", self.matching.diagnostics.get("stage_snapshots", ())
        ):
            if not isinstance(snapshot, StageSnapshot):
                raise ValueError("matching stage snapshots must be StageSnapshot values")
            snapshots.append(
                StageSnapshot(
                    f"matching.{snapshot.path}",
                    snapshot.outcome,
                    snapshot.candidate_ids,
                )
            )
        for path, stage, ids in (
            ("matching", self.matching.outcome, self.matching.candidates.identities),
            ("reranking", self.reranking.outcome, self.candidates.identities),
        ):
            if not any(snapshot.path == path for snapshot in snapshots):
                skipped_after_empty = self.outcome == PipelineOutcome.EMPTY_RETRIEVAL
                snapshot_outcome = StageOutcome.SKIPPED if skipped_after_empty else stage
                snapshots.append(
                    StageSnapshot(
                        path,
                        snapshot_outcome,
                        None
                        if snapshot_outcome in {StageOutcome.SKIPPED, StageOutcome.FAILED}
                        or (path == "reranking" and self.outcome == PipelineOutcome.MATCH_REJECTED)
                        else ids,
                    )
                )
        if len({snapshot.path for snapshot in snapshots}) != len(snapshots):
            raise ValueError("pipeline stage snapshot paths must be unique")
        object.__setattr__(self, "stage_snapshots", tuple(snapshots))


@dataclass(frozen=True)
class PipelineBatchResult:
    """The results of a batch of queries.

    Attributes:
        results: One result per query, in the order of the queries.
        preparation_timings: Duration in seconds of the preparation shared by the batch,
            under "catalogue" and "batch".

    Raises:
        ValueError: If a duration is negative or not finite.
    """

    results: tuple[PipelineResult, ...]
    preparation_timings: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        timings = dict(self.preparation_timings)
        if any(value < 0 or not math.isfinite(value) for value in timings.values()):
            raise ValueError("preparation timings must be finite and non-negative")
        object.__setattr__(self, "results", tuple(self.results))
        object.__setattr__(self, "preparation_timings", _readonly(timings))


class Preparation(Protocol):
    """Builds the representations that the other components require."""

    def query_id(self, query: object) -> str:
        """Return the identifier of a query."""
        ...

    def validate_requirements(self, requirements: ComponentRequirements) -> None:
        """Check that the component can build every representation.

        Raises:
            ValueError: If it cannot.
        """
        ...

    def prepare_catalogue(
        self, catalogue: object, requirements: tuple[RepresentationRequirement, ...]
    ) -> PreparedCatalogueContext:
        """Build the representations of the catalogue, once per batch."""
        ...

    def prepare_batch(
        self,
        queries: Sequence[object],
        catalogue: PreparedCatalogueContext,
        requirements: tuple[RepresentationRequirement, ...],
    ) -> Sequence[PreparedQueryContext]:
        """Build the representations that a whole batch shares.

        Returns:
            One context per query, in the order of the queries.
        """
        ...

    def prepare_query(
        self,
        query: PreparedQueryContext,
        catalogue: PreparedCatalogueContext,
        requirements: tuple[RepresentationRequirement, ...],
    ) -> PreparedQueryContext:
        """Add the representations that are built for one query at a time."""
        ...


class Retriever(Protocol):
    """Proposes candidates for a query.

    Attributes:
        requirements: The representations that the component reads.
    """

    requirements: ComponentRequirements

    def retrieve(
        self, query: PreparedQueryContext, catalogue: PreparedCatalogueContext
    ) -> CandidateBatch:
        """Return the candidates, best first."""
        ...


class Matcher(Protocol):
    """Accepts or rejects the candidates of a query. It cannot add any.

    Attributes:
        requirements: The representations that the component reads.
    """

    requirements: ComponentRequirements

    def match(
        self,
        query: PreparedQueryContext,
        catalogue: PreparedCatalogueContext,
        candidates: CandidateBatch,
    ) -> MatchResult:
        """Return the decision, with the accepted candidates."""
        ...


class Reranker(Protocol):
    """Reorders the candidates of a query. It cannot add any.

    Attributes:
        requirements: The representations that the component reads.
    """

    requirements: ComponentRequirements

    def rerank(
        self,
        query: PreparedQueryContext,
        catalogue: PreparedCatalogueContext,
        candidates: CandidateBatch,
    ) -> RerankResult:
        """Return the decision, with the new order of the candidates."""
        ...

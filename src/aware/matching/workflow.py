"""Compose named searches, fusions and refinements over arbitrary records."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import cast

from aware.matching.contracts import (
    Candidate,
    CandidateBatch,
    ComponentRequirements,
    PipelineResult,
    PipelineSpec,
    PreparedCatalogueContext,
    PreparedQueryContext,
    StageOutcome,
    StageSnapshot,
    StageTraceError,
)
from aware.matching.eligibility import run_excluding
from aware.matching.engine import ComponentRegistry, Pipeline
from aware.matching.preparation import BuilderPreparation


@dataclass(frozen=True)
class MatchContext:
    """What a stage receives.

    Attributes:
        query: The query.
        catalogue: The eligible records, by identifier.
        current: The candidates of the previous stage.
        outputs: The candidates of every earlier stage, by stage name. `initial` is the
            retriever of the pipeline, if there is one.
        query_id: Identifier of the query.
    """

    query: object
    catalogue: Mapping[str, object]
    current: CandidateBatch
    outputs: Mapping[str, CandidateBatch]
    query_id: str


MatchStage = Callable[[MatchContext], CandidateBatch]


def scoring_stage(
    score: Callable[[object, object], float | None], *, top_k: int | None = None
) -> MatchStage:
    """Score all eligible records. None discards a record, zero keeps it.

    Args:
        score: Returns the score of a record, given the query and the record.
        top_k: Number of candidates to keep. All by default.

    Raises:
        ValueError: If `top_k` is not a positive integer.
    """
    if top_k is not None and (type(top_k) is not int or top_k <= 0):
        raise ValueError("top_k must be a positive integer")

    def rank(ctx: MatchContext) -> CandidateBatch:
        items = []
        for key, value in ctx.catalogue.items():
            value_score = score(ctx.query, value)
            if value_score is not None:
                items.append(Candidate(key, scores={"score": value_score}))
        items.sort(key=lambda c: (-c.scores["score"], c.catalogue_id))
        return CandidateBatch(tuple(items[:top_k]))

    return rank


class _Stages:
    def __init__(self, stages: Mapping[str, MatchStage], base: Pipeline | None):
        if not stages or any(
            not name.strip() or "." in name or not callable(fn) for name, fn in stages.items()
        ):
            raise ValueError("Expected named callable stages without dots")
        self.base = base
        self.stages = tuple(stages.items())
        self.requirements = (
            getattr(base.retriever, "requirements", ComponentRequirements())
            if base
            else ComponentRequirements()
        )

    def retrieve(
        self, query: PreparedQueryContext, catalogue: PreparedCatalogueContext
    ) -> CandidateBatch:
        current = CandidateBatch()
        outputs: dict[str, CandidateBatch] = {}
        trace: list[StageSnapshot] = []

        def record(name: str, batch: CandidateBatch) -> None:
            if not isinstance(batch, CandidateBatch) or any(
                k not in catalogue.records for k in batch.identities
            ):
                raise ValueError("Invalid batch or ineligible candidate")
            outputs[name] = batch
            trace.append(
                StageSnapshot(
                    name,
                    StageOutcome.COMPLETED if batch.candidates else StageOutcome.EMPTY,
                    batch.identities,
                )
            )

        name = "initial"
        try:
            if self.base:
                current = self.base.retriever.retrieve(query, catalogue)
                record(name, current)
                trace.extend(
                    StageSnapshot(f"initial.{s.path}", s.outcome, s.candidate_ids)
                    for s in current.snapshots
                )
            for name, fn in self.stages:
                context = MatchContext(
                    query.source,
                    catalogue.records,
                    current,
                    MappingProxyType(outputs.copy()),
                    query.query_id,
                )
                current = fn(context)
                record(name, current)
        except Exception as exc:
            trace.append(StageSnapshot(name, StageOutcome.FAILED, None))
            raise StageTraceError(f"{name}: {type(exc).__name__}", trace) from exc
        return CandidateBatch(current.candidates, current.source_provenance, tuple(trace))


class MatchingWorkflow:
    """Run a pipeline or an ordered mapping of stages, optionally combining both.

    Stages follow the initial retrieval and precede the pipeline matcher and reranker.
    Queries must be independent of other queries sharing the same catalogue view.

    Args:
        pipeline: The pipeline to run, or to extend with `stages`.
        query_id: Returns the identifier of a query. Required without a pipeline, which
            otherwise provides it.
        stages: The stages to run in order, by name. A name cannot contain a dot.
        eligible: Whether a query may see a record, given the query, the identifier of the
            record and the record. By default, it may see all of them.

    Raises:
        ValueError: If the arguments are missing, invalid or contradictory.
    """

    def __init__(
        self,
        pipeline: Pipeline | None = None,
        *,
        query_id: Callable[[object], str] | None = None,
        stages: Mapping[str, MatchStage] | None = None,
        eligible: Callable[[object, str, object], bool] | None = None,
    ):
        self.eligible = eligible
        if pipeline is not None:
            if query_id is not None or (stages and "initial" in stages):
                raise ValueError("Existing pipelines provide query_id and initial retrieval")
            if not stages:
                self.pipeline = pipeline
                return
            prep = pipeline.preparation
        else:
            if query_id is None:
                raise ValueError("query_id is required")
            prep = BuilderPreparation(
                (),
                catalogue_records=lambda source: cast(Mapping[str, object], source),
                query_id=query_id,
            )
        chain = _Stages(stages or {}, pipeline)
        matcher = pipeline.matcher if pipeline else None
        reranker = pipeline.reranker if pipeline else None
        self.pipeline = Pipeline(
            PipelineSpec(
                "prepare", "chain", "match" if matcher else None, "rank" if reranker else None
            ),
            ComponentRegistry(
                preparations={"prepare": lambda _: prep},
                retrievers={"chain": lambda _: chain},
                matchers={"match": lambda _: matcher},
                rerankers={"rank": lambda _: reranker},
            ),
        )

    @classmethod
    def from_scorer(
        cls,
        *,
        query_id: Callable[[object], str],
        score: Callable[[object, object], float | None],
        eligible: Callable[[object, str, object], bool] | None = None,
        top_k: int | None = None,
    ) -> MatchingWorkflow:
        """Build a workflow with one stage, which scores all eligible records.

        Args:
            query_id: Returns the identifier of a query.
            score: Returns the score of a record, given the query and the record. None discards
                the record.
            eligible: Whether a query may see a record, given the query, the identifier of the
                record and the record.
            top_k: Number of candidates to keep. All by default.
        """
        return cls(
            query_id=query_id,
            stages={"score": scoring_stage(score, top_k=top_k)},
            eligible=eligible,
        )

    def run_batch(
        self,
        catalogue: Mapping[str, object],
        queries: Sequence[object],
        *,
        excluded_by_id: Mapping[str, Collection[str]] | None = None,
    ) -> tuple[PipelineResult, ...]:
        """Run the workflow for several queries.

        Args:
            catalogue: The records, by identifier.
            queries: The queries, each with its own identifier.
            excluded_by_id: Identifiers of the records to hide, by query identifier. They add to
                those that `eligible` refuses.

        Returns:
            One result per query, in order.

        Raises:
            ValueError: If a query identifier or an exclusion is invalid.
        """
        exclusions = dict(excluded_by_id or {})
        if self.eligible:
            for query in queries:
                key = self.pipeline.preparation.query_id(query)
                raw = exclusions.get(key, ())
                if isinstance(raw, (str, bytes)):
                    raise ValueError("Invalid exclusions")
                blocked = set(raw)
                for k, v in catalogue.items():
                    if k not in blocked and not self.eligible(query, k, v):
                        blocked.add(k)
                exclusions[key] = blocked
        return run_excluding(self.pipeline, catalogue, queries, excluded_by_id=exclusions)

    def run(
        self, catalogue: Mapping[str, object], query: object, *, excluded: Collection[str] = ()
    ) -> PipelineResult:
        """Run the workflow for one query.

        Args:
            catalogue: The records, by identifier.
            query: The query.
            excluded: Identifiers of the records to hide.

        Returns:
            The result of the query.

        Raises:
            ValueError: If the query identifier or an exclusion is invalid.
        """
        return self.run_batch(
            catalogue, [query], excluded_by_id={self.pipeline.preparation.query_id(query): excluded}
        )[0]


def reciprocal_rank_fusion(*sources: str, offset: int = 60) -> MatchStage:
    """Combine named rankings without assuming comparable score scales.

    Each ranking adds `1 / (offset + rank)` to the score of a candidate.

    Args:
        *sources: Names of the stages to combine.
        offset: Constant that reduces the lead of the first ranks.

    Raises:
        ValueError: If no stage is named, one is named twice, or the offset is negative.
    """
    if not sources or len(set(sources)) != len(sources) or offset < 0:
        raise ValueError("Provide distinct rankings and a nonnegative offset")

    def fuse(ctx: MatchContext) -> CandidateBatch:
        totals: dict[str, float] = {}
        for source in sources:
            for rank, key in enumerate(ctx.outputs[source].identities, 1):
                totals[key] = totals.get(key, 0.0) + 1 / (offset + rank)
        order = sorted(totals, key=lambda k: (-totals[k], k))
        return CandidateBatch(tuple(Candidate(k, scores={"rrf": totals[k]}) for k in order))

    return fuse


def rerank_stage(order: Callable[[MatchContext], Sequence[str]]) -> MatchStage:
    """Validate a local or remote ranking before accepting it.

    Args:
        order: Returns the identifiers of the current candidates, best first. It must list
            each of them once.
    """

    def rerank(ctx: MatchContext) -> CandidateBatch:
        if not ctx.current.candidates:
            return ctx.current
        keys = order(ctx)
        if isinstance(keys, (str, bytes)):
            raise ValueError("Expected an ordered sequence of IDs")
        ids = tuple(keys)
        items = {c.catalogue_id: c for c in ctx.current.candidates}
        if len(ids) != len(items) or set(ids) != items.keys():
            raise ValueError("Expected a permutation of the current candidates")
        return CandidateBatch(tuple(items[k] for k in ids), ctx.current.source_provenance)

    return rerank

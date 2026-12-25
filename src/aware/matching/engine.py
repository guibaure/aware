"""Build pipelines from registered components, and run them on batches of queries."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import cast

from aware.matching.contracts import (
    CandidateBatch,
    ComponentRequirements,
    ComponentSelection,
    Matcher,
    MatchResult,
    PipelineBatchResult,
    PipelineOutcome,
    PipelineResult,
    PipelineSpec,
    Preparation,
    PreparedCatalogueContext,
    PreparedQueryContext,
    RepresentationRequirement,
    Reranker,
    RerankResult,
    Retriever,
    StageOutcome,
    StageSnapshot,
)
from aware.matching.transitions import RecoveryError, checkpoint


def _component_requirements(component: object, kind: str) -> ComponentRequirements:
    requirements = getattr(component, "requirements", ComponentRequirements())
    if not isinstance(requirements, ComponentRequirements):
        raise ValueError(f"{kind} requirements must be ComponentRequirements")
    return requirements


class ComponentRegistry:
    """The factories that build the components of a pipeline.

    A factory takes the parameters of a selection and returns a component.

    Args:
        preparations: Factories of preparation components, by name.
        retrievers: Factories of retrievers, by name.
        matchers: Factories of matchers, by name.
        rerankers: Factories of rerankers, by name.
    """

    def __init__(
        self,
        *,
        preparations: Mapping[str, Callable[[Mapping[str, object]], object]],
        retrievers: Mapping[str, Callable[[Mapping[str, object]], object]],
        matchers: Mapping[str, Callable[[Mapping[str, object]], object]] | None = None,
        rerankers: Mapping[str, Callable[[Mapping[str, object]], object]] | None = None,
    ):
        self._factories = {
            "preparation": dict(preparations),
            "retriever": dict(retrievers),
            "matcher": dict(matchers or {}),
            "reranker": dict(rerankers or {}),
        }

    def build(self, kind: str, selection: ComponentSelection) -> object:
        """Build a component.

        Args:
            kind: "preparation", "retriever", "matcher" or "reranker".
            selection: Name of the component, and its parameters.

        Returns:
            The component.

        Raises:
            ValueError: If the name is unknown, the factory fails, or the component does not
                implement the contract of its kind.
        """
        try:
            factory = self._factories[kind][selection.name]
        except KeyError as exc:
            raise ValueError(f"unknown {kind} component {selection.name!r}") from exc
        try:
            component = factory(selection.parameters)
        except RecoveryError:
            raise
        except Exception as exc:
            raise ValueError(
                f"cannot configure {kind} component {selection.name!r}: {exc}"
            ) from exc
        if kind == "preparation":
            methods: tuple[str, ...] = (
                "query_id",
                "validate_requirements",
                "prepare_catalogue",
                "prepare_batch",
                "prepare_query",
            )
        else:
            method = {
                "retriever": "retrieve",
                "matcher": "match",
                "reranker": "rerank",
            }[kind]
            methods = (method,)
        if any(not callable(getattr(component, method, None)) for method in methods):
            raise ValueError(f"{kind} component {selection.name!r} does not implement its contract")
        if kind != "preparation":
            _component_requirements(component, kind)
        return component


class Pipeline:
    """Runs preparation, retrieval, matching and reranking, in that order.

    An error in a component does not propagate. The result of each affected query names
    the stage that failed.

    Args:
        spec: The components to use.
        registry: The factories that build them.

    Raises:
        ValueError: If a component cannot be built, or if preparation cannot supply a
            representation that another component requires.
    """

    def __init__(self, spec: PipelineSpec, registry: ComponentRegistry):
        if not isinstance(spec.preparation, ComponentSelection):
            raise ValueError("PipelineSpec requires a preparation component")
        if not isinstance(spec.retriever, ComponentSelection):
            raise ValueError("PipelineSpec requires a retriever component")
        self.spec = spec
        self.preparation = cast(Preparation, registry.build("preparation", spec.preparation))
        self.retriever = cast(Retriever, registry.build("retriever", spec.retriever))
        self.matcher = (
            cast(Matcher, registry.build("matcher", cast(ComponentSelection, spec.matcher)))
            if spec.matcher is not None
            else None
        )
        self.reranker = (
            cast(Reranker, registry.build("reranker", cast(ComponentSelection, spec.reranker)))
            if spec.reranker is not None
            else None
        )
        self.requirements = ComponentRequirements.union(
            [
                _component_requirements(self.retriever, "retriever"),
                *(
                    [_component_requirements(self.matcher, "matcher")]
                    if self.matcher is not None
                    else []
                ),
                *(
                    [_component_requirements(self.reranker, "reranker")]
                    if self.reranker is not None
                    else []
                ),
            ]
        )
        self.preparation.validate_requirements(self.requirements)

    def run(self, catalogue: object, query: object) -> PipelineResult:
        """Run the pipeline for one query.

        Args:
            catalogue: The catalogue, in the form that the preparation component expects.
            query: The query.

        Returns:
            The result of the query.
        """
        batch = self.run_batch(catalogue, (query,))
        return batch.results[0]

    def run_batch(self, catalogue: object, queries: Sequence[object]) -> PipelineBatchResult:
        """Run the pipeline for several queries, and prepare the catalogue once.

        Args:
            catalogue: The catalogue, in the form that the preparation component expects.
            queries: The queries, each with its own identifier.

        Returns:
            One result per query, in order, and the duration of the shared preparation.

        Raises:
            ValueError: If a query identifier is empty or repeated.
        """
        raw_queries = tuple(queries)
        if not raw_queries:
            return PipelineBatchResult(())
        query_ids = tuple(self.preparation.query_id(query) for query in raw_queries)
        if any(not isinstance(value, str) or not value.strip() for value in query_ids):
            raise ValueError("each query must have a non-empty query_id")
        if len(set(query_ids)) != len(query_ids):
            raise ValueError("query batch contains duplicate query identifiers")
        preparation_timings: dict[str, float] = {}

        started = time.perf_counter()
        try:
            prepared_catalogue = checkpoint(
                "catalogue",
                self.preparation.prepare_catalogue,
                catalogue,
                self.requirements.catalogue,
                shared=lambda: catalogue,
            )
            if not isinstance(prepared_catalogue, PreparedCatalogueContext):
                raise TypeError("prepare_catalogue must return PreparedCatalogueContext")
            if prepared_catalogue.provenance.lifecycle != "catalogue":
                raise ValueError("prepare_catalogue must report the catalogue lifecycle")
            _require_representations(
                prepared_catalogue.representations, self.requirements.catalogue, "catalogue"
            )
        except RecoveryError:
            raise
        except Exception as exc:
            preparation_timings["catalogue"] = time.perf_counter() - started
            message = _error_message(exc)
            return PipelineBatchResult(
                tuple(
                    _failed_result(query_id, "prepare_catalogue", message) for query_id in query_ids
                ),
                preparation_timings,
            )
        preparation_timings["catalogue"] = time.perf_counter() - started

        started = time.perf_counter()
        try:
            prepared_batch = tuple(
                checkpoint(
                    "batch",
                    self.preparation.prepare_batch,
                    raw_queries,
                    prepared_catalogue,
                    self.requirements.batch_query,
                    shared=lambda: (raw_queries, prepared_catalogue),
                )
            )
            _validate_batch_contexts(raw_queries, query_ids, prepared_batch)
            for context in prepared_batch:
                _require_representations(
                    context.representations, self.requirements.batch_query, "batch query"
                )
        except RecoveryError:
            raise
        except Exception as exc:
            preparation_timings["batch"] = time.perf_counter() - started
            message = _error_message(exc)
            return PipelineBatchResult(
                tuple(_failed_result(query_id, "prepare_batch", message) for query_id in query_ids),
                preparation_timings,
            )
        preparation_timings["batch"] = time.perf_counter() - started

        results = tuple(
            checkpoint(
                "query:" + query_id, self._run_prepared, query_id, batch_context, prepared_catalogue
            )
            for query_id, batch_context in zip(query_ids, prepared_batch, strict=True)
        )
        return PipelineBatchResult(results, preparation_timings)

    def _run_prepared(
        self,
        query_id: str,
        batch_context: PreparedQueryContext,
        catalogue: PreparedCatalogueContext,
    ) -> PipelineResult:
        timings: dict[str, float] = {}
        try:
            started = time.perf_counter()
            query = checkpoint(
                "prepare_query",
                self.preparation.prepare_query,
                batch_context,
                catalogue,
                self.requirements.query,
            )
            timings["query_preparation"] = time.perf_counter() - started
            if not isinstance(query, PreparedQueryContext):
                raise TypeError("prepare_query must return PreparedQueryContext")
            if query.query_id != query_id:
                raise ValueError("prepare_query changed the query identifier")
            if query.provenance.lifecycle != "query":
                raise ValueError("prepare_query must report the query lifecycle")
            _require_representations(
                query.representations,
                (*self.requirements.batch_query, *self.requirements.query),
                "query",
            )
        except RecoveryError:
            raise
        except Exception as exc:
            timings["query_preparation"] = time.perf_counter() - started
            return _failed_result(
                query_id,
                "prepare_query",
                _error_message(exc),
                timings=timings,
            )

        try:
            started = time.perf_counter()
            retrieval = checkpoint("retrieval", self.retriever.retrieve, query, catalogue)
            timings["retrieval"] = time.perf_counter() - started
            if not isinstance(retrieval, CandidateBatch):
                raise TypeError("retrieve must return CandidateBatch")
        except RecoveryError:
            raise
        except Exception as exc:
            timings["retrieval"] = time.perf_counter() - started
            return _failed_result(
                query_id,
                "retrieval",
                _error_message(exc),
                timings=timings,
                snapshots=tuple(
                    StageSnapshot(
                        f"retrieval.{snapshot.path}",
                        snapshot.outcome,
                        snapshot.candidate_ids,
                    )
                    for snapshot in getattr(exc, "snapshots", ())
                ),
            )

        retrieval_outcome = StageOutcome.COMPLETED if retrieval.candidates else StageOutcome.EMPTY
        if not retrieval.candidates:
            empty_match = MatchResult(retrieval, outcome=StageOutcome.EMPTY)
            empty_rerank = RerankResult(outcome=StageOutcome.EMPTY)
            return PipelineResult(
                query_id,
                retrieval,
                retrieval_outcome,
                empty_match,
                empty_rerank,
                retrieval,
                PipelineOutcome.EMPTY_RETRIEVAL,
                timings=timings,
            )

        if self.matcher is None:
            matching = MatchResult(retrieval, outcome=StageOutcome.SKIPPED)
        else:
            try:
                started = time.perf_counter()
                matching = checkpoint("matching", self.matcher.match, query, catalogue, retrieval)
                elapsed = time.perf_counter() - started
                if not isinstance(matching, MatchResult):
                    raise TypeError("match must return MatchResult")
                matching = replace(matching, elapsed_seconds=elapsed)
                matching = _normalise_match_result(retrieval, matching)
                timings["matching"] = elapsed
            except RecoveryError:
                raise
            except Exception as exc:
                elapsed = time.perf_counter() - started
                timings["matching"] = elapsed
                return _failed_result(
                    query_id,
                    "matching",
                    _error_message(exc),
                    retrieval=retrieval,
                    matching=MatchResult(
                        retrieval,
                        outcome=StageOutcome.FAILED,
                        elapsed_seconds=elapsed,
                        error=_error_message(exc),
                    ),
                    timings=timings,
                )

        if matching.outcome == StageOutcome.FAILED:
            return _failed_result(
                query_id,
                "matching",
                matching.error or "matcher reported failure",
                retrieval=retrieval,
                matching=matching,
                timings=timings,
            )
        if matching.outcome == StageOutcome.REJECTED:
            return PipelineResult(
                query_id,
                retrieval,
                retrieval_outcome,
                matching,
                RerankResult(outcome=StageOutcome.SKIPPED),
                matching.candidates,
                PipelineOutcome.MATCH_REJECTED,
                diagnostics={"matching": dict(matching.diagnostics)},
                timings=timings,
            )

        current = matching.candidates
        if self.reranker is None:
            reranking = RerankResult(outcome=StageOutcome.SKIPPED)
            return PipelineResult(
                query_id,
                retrieval,
                retrieval_outcome,
                matching,
                reranking,
                current,
                PipelineOutcome.COMPLETED,
                diagnostics={"matching": dict(matching.diagnostics)},
                timings=timings,
            )

        try:
            started = time.perf_counter()
            reranking = checkpoint("reranking", self.reranker.rerank, query, catalogue, current)
            elapsed = time.perf_counter() - started
            if not isinstance(reranking, RerankResult):
                raise TypeError("rerank must return RerankResult")
            reranking = replace(reranking, elapsed_seconds=elapsed)
            timings["reranking"] = elapsed
            if reranking.outcome == StageOutcome.FAILED:
                return _failed_result(
                    query_id,
                    "reranking",
                    reranking.error or "reranker reported failure",
                    retrieval=retrieval,
                    matching=matching,
                    reranking=reranking,
                    candidates=current,
                    timings=timings,
                )
            if reranking.outcome == StageOutcome.ABSTAINED:
                return PipelineResult(
                    query_id,
                    retrieval,
                    retrieval_outcome,
                    matching,
                    reranking,
                    CandidateBatch(source_provenance=current.source_provenance),
                    PipelineOutcome.RERANKER_ABSTAINED,
                    diagnostics={
                        "matching": dict(matching.diagnostics),
                        "reranking": dict(reranking.diagnostics),
                    },
                    timings=timings,
                )
            if reranking.outcome == StageOutcome.SKIPPED:
                ordered = current
            elif reranking.outcome == StageOutcome.COMPLETED:
                ordered = _normalise_rerank(current, reranking)
            else:
                raise ValueError(f"unsupported reranker outcome: {reranking.outcome.value}")
        except RecoveryError:
            raise
        except Exception as exc:
            elapsed = time.perf_counter() - started
            timings["reranking"] = elapsed
            return _failed_result(
                query_id,
                "reranking",
                _error_message(exc),
                retrieval=retrieval,
                matching=matching,
                reranking=RerankResult(outcome=StageOutcome.FAILED, error=_error_message(exc)),
                candidates=current,
                timings=timings,
            )

        return PipelineResult(
            query_id,
            retrieval,
            retrieval_outcome,
            matching,
            reranking,
            ordered,
            PipelineOutcome.COMPLETED,
            diagnostics={
                "matching": dict(matching.diagnostics),
                "reranking": dict(reranking.diagnostics),
            },
            timings=timings,
        )


def _require_representations(
    available: Mapping[str, object],
    requirements: Sequence[RepresentationRequirement],
    lifecycle: str,
) -> None:
    missing = [
        requirement.name
        for requirement in requirements
        if available.get(requirement.identity) is None
    ]
    if missing:
        names = ", ".join(sorted(set(missing)))
        raise ValueError(
            f"{lifecycle} preparation did not provide required representations: {names}"
        )


def _validate_batch_contexts(
    raw_queries: Sequence[object],
    query_ids: Sequence[str],
    contexts: Sequence[PreparedQueryContext],
) -> None:
    if len(contexts) != len(raw_queries):
        raise ValueError("prepare_batch must return one context per query")
    for index, (query_id, context) in enumerate(zip(query_ids, contexts, strict=True)):
        if not isinstance(context, PreparedQueryContext):
            raise TypeError(f"prepare_batch result {index} must be PreparedQueryContext")
        if context.query_id != query_id:
            raise ValueError("prepare_batch changed query order or query identifiers")
        if context.provenance.lifecycle != "batch":
            raise ValueError("prepare_batch must report the batch lifecycle")


def _normalise_match_result(incoming: CandidateBatch, result: MatchResult) -> MatchResult:
    if result.outcome in {StageOutcome.FAILED, StageOutcome.SKIPPED}:
        return replace(result, candidates=incoming)
    returned = result.candidates
    incoming_by_id = {candidate.catalogue_id: candidate for candidate in incoming.candidates}
    returned_by_id = {candidate.catalogue_id: candidate for candidate in returned.candidates}
    unknown = set(returned_by_id) - set(incoming_by_id)
    if unknown:
        raise ValueError(f"matcher introduced candidate {sorted(unknown)[0]!r}")
    ordered = returned.candidates
    outcome = result.outcome
    if not ordered and incoming.candidates and outcome == StageOutcome.COMPLETED:
        outcome = StageOutcome.REJECTED
    if outcome == StageOutcome.REJECTED and ordered:
        raise ValueError("rejected matcher result contains candidates")
    if outcome not in {StageOutcome.COMPLETED, StageOutcome.REJECTED, StageOutcome.SKIPPED}:
        raise ValueError(f"unsupported matcher outcome: {outcome.value}")
    provenance = {**incoming.source_provenance, **returned.source_provenance}
    return replace(result, candidates=CandidateBatch(ordered, provenance), outcome=outcome)


def _normalise_rerank(incoming: CandidateBatch, result: RerankResult) -> CandidateBatch:
    incoming_ids = incoming.identities
    if len(result.ordered_ids) != len(set(result.ordered_ids)):
        raise ValueError("reranker returned duplicate candidate identities")
    unknown = set(result.ordered_ids) - set(incoming_ids)
    if unknown:
        raise ValueError(f"reranker introduced candidate {sorted(unknown)[0]!r}")
    ordered_ids = (
        *result.ordered_ids,
        *(key for key in incoming_ids if key not in result.ordered_ids),
    )
    by_id = {candidate.catalogue_id: candidate for candidate in incoming.candidates}
    return CandidateBatch(
        tuple(by_id[key] for key in ordered_ids),
        incoming.source_provenance,
    )


def _error_message(error: Exception) -> str:
    message = str(error).strip() or "unknown component failure"
    return f"{type(error).__name__}: {message}"


def _failed_result(
    query_id: str,
    stage: str,
    error: str,
    *,
    retrieval: CandidateBatch | None = None,
    matching: MatchResult | None = None,
    reranking: RerankResult | None = None,
    candidates: CandidateBatch | None = None,
    timings: Mapping[str, float] | None = None,
    snapshots: tuple[StageSnapshot, ...] = (),
) -> PipelineResult:
    retrieval = retrieval or CandidateBatch()
    matching = matching or MatchResult(retrieval, outcome=StageOutcome.SKIPPED)
    reranking = reranking or RerankResult(outcome=StageOutcome.SKIPPED)
    return PipelineResult(
        query_id,
        retrieval,
        (
            StageOutcome.SKIPPED
            if stage in {"prepare_catalogue", "prepare_batch", "prepare_query"}
            else StageOutcome.FAILED
            if stage == "retrieval"
            else StageOutcome.COMPLETED
        ),
        matching,
        reranking,
        candidates or retrieval,
        PipelineOutcome.EXECUTION_FAILED,
        diagnostics={"failed_stage": stage},
        timings=timings or {},
        failure_stage=stage,
        error=error,
        stage_snapshots=snapshots,
    )

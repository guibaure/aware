from dataclasses import dataclass

import pytest

from aware.matching import (
    Candidate,
    CandidateBatch,
    ComponentRegistry,
    ComponentRequirements,
    ComponentSelection,
    MatchResult,
    Pipeline,
    PipelineOutcome,
    PipelineSpec,
    PreparedCatalogueContext,
    PreparedQueryContext,
    RerankResult,
    StageOutcome,
)
from aware.matching.contracts import PreparationProvenance, StageTraceError


@dataclass(frozen=True)
class Query:
    query_id: str


class Preparation:
    def __init__(self, fail_at=None):
        self.fail_at = fail_at

    def _maybe_fail(self, stage):
        if self.fail_at == stage:
            raise RuntimeError(f"{stage} down")

    def query_id(self, query):
        return query.query_id

    def validate_requirements(self, requirements):
        pass

    def prepare_catalogue(self, catalogue, requirements):
        self._maybe_fail("catalogue")
        return PreparedCatalogueContext(catalogue, catalogue)

    def prepare_batch(self, queries, catalogue, requirements):
        self._maybe_fail("batch")
        return tuple(
            PreparedQueryContext(query.query_id, query, provenance=PreparationProvenance("batch"))
            for query in queries
        )

    def prepare_query(self, query, catalogue, requirements):
        self._maybe_fail("query")
        return PreparedQueryContext(query.query_id, query.source)


class Retrieval:
    requirements = ComponentRequirements()

    def __init__(self, result=None):
        self.result = result

    def retrieve(self, query, catalogue):
        if isinstance(self.result, Exception):
            raise self.result
        if self.result is not None:
            return self.result
        return CandidateBatch(tuple(Candidate(key) for key in catalogue.records))


class Matching:
    requirements = ComponentRequirements()

    def __init__(self, result):
        self.result = result

    def match(self, query, catalogue, candidates):
        if isinstance(self.result, Exception):
            raise self.result
        return candidates if self.result == "same" else self.result


class Reranking:
    requirements = ComponentRequirements()

    def __init__(self, result):
        self.result = result

    def rerank(self, query, catalogue, candidates):
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def registry(*, preparation=None, retrieval=None, matcher=None, reranker=None):
    return ComponentRegistry(
        preparations={"prep": lambda parameters: preparation or Preparation()},
        retrievers={"ret": lambda parameters: retrieval or Retrieval()},
        matchers={"mat": lambda parameters: matcher},
        rerankers={"rer": lambda parameters: reranker},
    )


def pipeline(*, matcher=None, reranker=None, **components):
    spec = PipelineSpec(
        "prep", "ret", "mat" if matcher is not None else None, "rer" if reranker else None
    )
    return Pipeline(spec, registry(matcher=matcher, reranker=reranker, **components))


CATALOGUE = {"a": object(), "b": object(), "c": object()}


def run(**components):
    return pipeline(**components).run(CATALOGUE, Query("q1"))


def ids(*keys):
    return CandidateBatch(tuple(Candidate(key) for key in keys))


def test_all_stages_run_in_order_and_are_timed():
    result = run(
        matcher=Matching(MatchResult(ids("a", "b"))),
        reranker=Reranking(RerankResult(("b",))),
    )
    assert result.outcome == PipelineOutcome.COMPLETED
    assert result.candidates.identities == ("b", "a")
    assert {"query_preparation", "retrieval", "matching", "reranking"} <= set(result.timings)
    assert [snapshot.path for snapshot in result.stage_snapshots] == [
        "retrieval",
        "matching",
        "reranking",
    ]


def test_reranker_skipped_outcome_keeps_the_incoming_order():
    result = run(reranker=Reranking(RerankResult(outcome=StageOutcome.SKIPPED)))
    assert result.outcome == PipelineOutcome.COMPLETED
    assert result.candidates.identities == ("a", "b", "c")


def test_empty_retrieval_stops_before_matching():
    result = run(retrieval=Retrieval(ids()), matcher=Matching(RuntimeError("never called")))
    assert result.outcome == PipelineOutcome.EMPTY_RETRIEVAL
    assert result.retrieval_outcome == StageOutcome.EMPTY
    assert result.failure_stage == ""


def test_matcher_that_keeps_nothing_rejects_the_match():
    result = run(matcher=Matching(MatchResult(ids())), reranker=Reranking(RerankResult()))
    assert result.outcome == PipelineOutcome.MATCH_REJECTED
    assert result.matching.outcome == StageOutcome.REJECTED
    assert result.reranking.outcome == StageOutcome.SKIPPED
    assert result.candidates.identities == ()


@pytest.mark.parametrize(
    "matcher_result,message",
    [
        (RuntimeError("matcher down"), "RuntimeError: matcher down"),
        ("not a result", "match must return MatchResult"),
        (MatchResult(ids("a", "z")), "matcher introduced candidate 'z'"),
        (MatchResult(ids(), outcome=StageOutcome.FAILED, error="bad input"), "bad input"),
        (MatchResult(ids(), outcome=StageOutcome.FAILED), "matcher reported failure"),
        (MatchResult(ids(), outcome=StageOutcome.EMPTY), "unsupported matcher outcome: empty"),
    ],
)
def test_matcher_failures_are_reported_without_raising(matcher_result, message):
    result = run(matcher=Matching(matcher_result))
    assert result.outcome == PipelineOutcome.EXECUTION_FAILED
    assert result.failure_stage == "matching"
    assert message in result.error


def test_reranker_abstention_returns_no_candidates():
    result = run(reranker=Reranking(RerankResult(outcome=StageOutcome.ABSTAINED)))
    assert result.outcome == PipelineOutcome.RERANKER_ABSTAINED
    assert result.candidates.identities == ()


@pytest.mark.parametrize(
    "reranker_result,message",
    [
        (RuntimeError("reranker down"), "RuntimeError: reranker down"),
        ("not a result", "rerank must return RerankResult"),
        (RerankResult(("a", "a")), "duplicate candidate identities"),
        (RerankResult(("z",)), "reranker introduced candidate 'z'"),
        (RerankResult(outcome=StageOutcome.FAILED, error="model missing"), "model missing"),
        (RerankResult(outcome=StageOutcome.FAILED), "reranker reported failure"),
        (RerankResult(outcome=StageOutcome.EMPTY), "unsupported reranker outcome: empty"),
    ],
)
def test_reranker_failures_are_reported_without_raising(reranker_result, message):
    result = run(reranker=Reranking(reranker_result))
    assert result.outcome == PipelineOutcome.EXECUTION_FAILED
    assert result.failure_stage == "reranking"
    assert message in result.error
    assert result.candidates.identities == ("a", "b", "c")


@pytest.mark.parametrize(
    "retrieval_result,message",
    [
        (RuntimeError("index down"), "RuntimeError: index down"),
        ("not a batch", "retrieve must return CandidateBatch"),
        (StageTraceError("traced", ()), "traced"),
    ],
)
def test_retrieval_failures_are_reported_without_raising(retrieval_result, message):
    result = run(retrieval=Retrieval(retrieval_result))
    assert result.outcome == PipelineOutcome.EXECUTION_FAILED
    assert result.failure_stage == "retrieval"
    assert result.retrieval_outcome == StageOutcome.FAILED
    assert message in result.error


@pytest.mark.parametrize("stage", ["catalogue", "batch", "query"])
def test_preparation_failures_fail_the_query_with_the_failing_stage(stage):
    result = run(preparation=Preparation(fail_at=stage))
    assert result.outcome == PipelineOutcome.EXECUTION_FAILED
    assert result.failure_stage == f"prepare_{stage}"
    assert f"{stage} down" in result.error
    assert result.retrieval_outcome == StageOutcome.SKIPPED


def test_a_catalogue_failure_fails_every_query_of_the_batch():
    batch = pipeline(preparation=Preparation(fail_at="catalogue")).run_batch(
        CATALOGUE, [Query("q1"), Query("q2")]
    )
    assert [result.query_id for result in batch.results] == ["q1", "q2"]
    assert {result.failure_stage for result in batch.results} == {"prepare_catalogue"}
    assert "catalogue" in batch.preparation_timings


def test_batch_keeps_query_order_and_prepares_the_catalogue_once():
    batch = pipeline().run_batch(CATALOGUE, [Query("q2"), Query("q1")])
    assert [result.query_id for result in batch.results] == ["q2", "q1"]
    assert set(batch.preparation_timings) == {"catalogue", "batch"}


def test_duplicate_query_identifiers_are_rejected_before_preparation():
    with pytest.raises(ValueError, match="duplicate query identifiers"):
        pipeline().run_batch(CATALOGUE, [Query("q1"), Query("q1")])


def test_registry_rejects_an_unknown_component_name():
    with pytest.raises(ValueError, match="unknown retriever component 'missing'"):
        registry().build("retriever", ComponentSelection("missing"))


def test_registry_reports_a_factory_that_fails():
    def broken(parameters):
        raise RuntimeError("bad parameters")

    components = ComponentRegistry(
        preparations={"prep": lambda parameters: Preparation()}, retrievers={"ret": broken}
    )
    with pytest.raises(ValueError, match="cannot configure retriever component 'ret'"):
        components.build("retriever", ComponentSelection("ret"))


def test_registry_rejects_a_component_without_its_method():
    components = ComponentRegistry(
        preparations={"prep": lambda parameters: Preparation()},
        retrievers={"ret": lambda parameters: object()},
    )
    with pytest.raises(ValueError, match="does not implement its contract"):
        components.build("retriever", ComponentSelection("ret"))


def test_registry_rejects_invalid_requirements_on_a_component():
    retrieval = Retrieval()
    retrieval.requirements = "invalid"
    with pytest.raises(ValueError, match="retriever requirements must be ComponentRequirements"):
        registry(retrieval=retrieval).build("retriever", ComponentSelection("ret"))


@pytest.mark.parametrize(
    "spec,message",
    [
        (PipelineSpec(None, "ret"), "preparation component"),
        (PipelineSpec("prep", None), "retriever component"),
    ],
)
def test_pipeline_requires_a_preparation_and_a_retriever(spec, message):
    with pytest.raises(ValueError, match=message):
        Pipeline(spec, registry())

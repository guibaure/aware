from dataclasses import dataclass

from aware.matching import (
    Candidate,
    CandidateBatch,
    ComponentRegistry,
    ComponentRequirements,
    Pipeline,
    PipelineOutcome,
    PipelineSpec,
    PreparedCatalogueContext,
    PreparedQueryContext,
)
from aware.matching.contracts import PreparationProvenance


@dataclass(frozen=True)
class Query:
    query_id: str


class Preparation:
    def query_id(self, query):
        return query.query_id

    def validate_requirements(self, requirements):
        assert requirements == ComponentRequirements()

    def prepare_catalogue(self, catalogue, requirements):
        return PreparedCatalogueContext(catalogue, catalogue)

    def prepare_batch(self, queries, catalogue, requirements):
        return tuple(
            PreparedQueryContext(
                query_id=query.query_id,
                source=query,
                provenance=PreparationProvenance("batch"),
            )
            for query in queries
        )

    def prepare_query(self, query, catalogue, requirements):
        return PreparedQueryContext(query_id=query.query_id, source=query.source)


class Retrieval:
    requirements = ComponentRequirements()

    def retrieve(self, query, catalogue):
        return CandidateBatch(tuple(Candidate(key) for key in catalogue.records))


def test_query_id_works_with_a_plain_query():
    registry = ComponentRegistry(
        preparations={"plain": lambda parameters: Preparation()},
        retrievers={"plain": lambda parameters: Retrieval()},
    )
    result = Pipeline(PipelineSpec("plain", "plain"), registry).run(
        {"item-1": object()}, Query("brief-1")
    )
    assert result.query_id == "brief-1"
    assert result.outcome == PipelineOutcome.COMPLETED
    assert result.candidates.identities == ("item-1",)
    assert [stage.path for stage in result.stage_snapshots] == [
        "retrieval",
        "matching",
        "reranking",
    ]


def test_context_uses_the_explicit_query_identifier():
    context = PreparedQueryContext(query_id="query-1", source=object())
    assert context.query_id == "query-1"

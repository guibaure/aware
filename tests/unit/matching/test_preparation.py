from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest

from aware.matching import (
    BuilderPreparation,
    Candidate,
    CandidateBatch,
    ComponentRegistry,
    ComponentRequirements,
    Pipeline,
    PipelineOutcome,
    PipelineSpec,
    PreparedRepresentation,
    RepresentationBuilder,
    RepresentationRequirement,
)


@dataclass(frozen=True)
class Document:
    number: str
    text: str


class Retriever:
    requirements = ComponentRequirements()

    def retrieve(self, query, catalogue):
        return CandidateBatch(tuple(Candidate(key) for key in catalogue.records))


def _pipeline(preparation, retriever=None):
    return Pipeline(
        PipelineSpec("prepare", "retrieve"),
        ComponentRegistry(
            preparations={"prepare": lambda parameters: preparation},
            retrievers={"retrieve": lambda parameters: retriever or Retriever()},
        ),
    )


def test_arbitrary_objects_use_explicit_identity_and_keep_default_projection():
    records = {"paragraph": Document("record", "catalogue text")}
    source = [records]
    queries = (Document("two", "second"), Document("one", "first"))
    seen = []
    requirement = RepresentationRequirement("tokens", "split-v1")
    builder = RepresentationBuilder(
        requirement,
        batch_query=lambda contexts, catalogue: [
            PreparedRepresentation(
                tuple(context.source.text.split()), input_identity=context.query_id
            )
            for context in contexts
        ],
    )
    preparation = BuilderPreparation(
        (builder,),
        catalogue_records=lambda value: value[0],
        query_id=lambda query: query.number,
    )

    class RecordingRetriever(Retriever):
        requirements = ComponentRequirements(batch_query=(requirement,))

        def retrieve(self, query, catalogue):
            seen.append(query)
            assert catalogue.records == records
            return super().retrieve(query, catalogue)

    batch = _pipeline(preparation, RecordingRetriever()).run_batch(source, queries)
    assert [result.query_id for result in batch.results] == ["two", "one"]
    assert all(result.outcome == PipelineOutcome.COMPLETED for result in batch.results)
    assert [query.source for query in seen] == list(queries)
    assert seen[0].source is queries[0]
    assert seen[0].representation(requirement) == ("second",)
    assert seen[0].provenance.input_identity == "two"
    assert seen[0].provenance.representation_identities == (requirement.identity,)


def test_query_projection_is_explicit_and_preserves_raw_identity():
    preparation = BuilderPreparation(
        (),
        catalogue_records=lambda source: source,
        query_id=lambda query: query.number,
        query_projection=lambda query: query.text.upper(),
    )
    catalogue = preparation.prepare_catalogue({}, ())
    contexts = preparation.prepare_batch((Document("id", "text"),), catalogue, ())
    assert (contexts[0].query_id, contexts[0].source) == ("id", "TEXT")


@pytest.mark.parametrize(
    "ids", [("same", "same"), ("", "ok"), ("  ", "ok"), (None, "ok"), (12, "ok")]
)
def test_invalid_ids_are_rejected_before_any_preparation(ids):
    calls = []
    preparation = BuilderPreparation(
        (),
        catalogue_records=lambda source: calls.append("catalogue") or {},
        query_id=lambda query: query,
    )
    with pytest.raises(ValueError, match=r"duplicate|non-empty"):
        _pipeline(preparation).run_batch(object(), ids)
    assert calls == []


def test_engine_validates_identifiers_from_custom_preparation():
    class InvalidPreparation(BuilderPreparation):
        def query_id(self, query):
            return 1

    preparation = InvalidPreparation(
        (),
        catalogue_records=lambda source: pytest.fail("prepared an invalid query"),
        query_id=lambda query: query,
    )
    with pytest.raises(ValueError, match="non-empty"):
        _pipeline(preparation).run(object(), object())


def test_empty_batch_never_prepares_or_identifies():
    preparation = BuilderPreparation(
        (),
        catalogue_records=lambda source: pytest.fail("catalogue prepared"),
        query_id=lambda query: pytest.fail("query identified"),
    )
    result = _pipeline(preparation).run_batch(object(), ())
    assert result.results == ()
    assert result.preparation_timings == {}


@pytest.mark.parametrize("replacement", [None, {}, {"replacement": object()}])
def test_prepared_records_are_replaced_only_by_the_explicit_field(replacement):
    records = {"original": object()}
    requirement = RepresentationRequirement("index", "v1")
    value = SimpleNamespace(records={"implicit": object()})
    preparation = BuilderPreparation(
        (
            RepresentationBuilder(
                requirement,
                catalogue=lambda source, context: PreparedRepresentation(
                    value, records=replacement
                ),
            ),
        ),
        catalogue_records=lambda source: source,
        query_id=lambda query: query,
    )
    result = preparation.prepare_catalogue(records, (requirement,))
    assert result.records == (records if replacement is None else replacement)
    assert result.representation(requirement) is value


@pytest.mark.parametrize(
    "lifecycle,stage",
    [
        ("catalogue", "prepare_catalogue"),
        ("batch_query", "prepare_batch"),
        ("query", "prepare_query"),
    ],
)
def test_missing_representations_fail_at_their_lifecycle(lifecycle, stage):
    requirement = RepresentationRequirement("required", "v1")

    class MissingPreparation(BuilderPreparation):
        def validate_requirements(self, requirements):
            pass

        def prepare_catalogue(self, catalogue, requirements):
            return super().prepare_catalogue(catalogue, ())

        def prepare_batch(self, queries, catalogue, requirements):
            return super().prepare_batch(queries, catalogue, ())

        def prepare_query(self, query, catalogue, requirements):
            return super().prepare_query(query, catalogue, ())

    retriever = Retriever()
    retriever.requirements = ComponentRequirements(**{lifecycle: (requirement,)})
    preparation = MissingPreparation(
        (), catalogue_records=lambda source: source, query_id=lambda query: query
    )
    result = _pipeline(preparation, retriever).run({}, "query")
    assert result.outcome == PipelineOutcome.EXECUTION_FAILED
    assert result.failure_stage == stage
    assert "required" in result.error


def test_batch_preparation_cannot_reorder_custom_query_identities():
    class ReversingPreparation(BuilderPreparation):
        def prepare_batch(self, queries, catalogue, requirements):
            return tuple(reversed(super().prepare_batch(queries, catalogue, requirements)))

    preparation = ReversingPreparation(
        (), catalogue_records=lambda source: source, query_id=lambda query: query
    )
    result = _pipeline(preparation).run_batch({}, ("one", "two"))
    assert [row.query_id for row in result.results] == ["one", "two"]
    assert all(row.failure_stage == "prepare_batch" for row in result.results)


def test_query_preparation_cannot_change_custom_identity():
    class RenamingPreparation(BuilderPreparation):
        def prepare_query(self, query, catalogue, requirements):
            return replace(
                super().prepare_query(query, catalogue, requirements), query_id="changed"
            )

    preparation = RenamingPreparation(
        (), catalogue_records=lambda source: source, query_id=lambda query: query
    )
    result = _pipeline(preparation).run({}, "query")
    assert result.query_id == "query"
    assert result.failure_stage == "prepare_query"

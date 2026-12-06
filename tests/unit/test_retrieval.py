import pytest

from aware.matching import (
    Candidate,
    CandidateBatch,
    ComponentRequirements,
    FusionRetriever,
    PreparedCatalogueContext,
    PreparedQueryContext,
    RefinedRetriever,
    RepresentationRequirement,
    StageOutcome,
    StageSnapshot,
)
from aware.matching.contracts import StageTraceError

QUERY = PreparedQueryContext("query-1", object())
CATALOGUE = PreparedCatalogueContext(object(), {})


def batch(*ids, provenance=None, snapshots=()):
    return CandidateBatch(tuple(Candidate(key) for key in ids), provenance or {}, snapshots)


def trace(result):
    return [(item.path, item.outcome, item.candidate_ids) for item in result.snapshots]


class Generator:
    requirements = ComponentRequirements()

    def __init__(self, result):
        self.result = result

    def retrieve(self, query, catalogue):
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class Assessor:
    requirements = ComponentRequirements()

    def __init__(self, result):
        self.result = result
        self.received = []

    def assess(self, query, catalogue, candidates):
        self.received.append(candidates.identities)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def test_refined_retriever_limits_the_pool_before_the_assessor_orders_it():
    assessor = Assessor(batch("b", "a", provenance={"assessor": "v1"}))
    retriever = RefinedRetriever(
        Generator(batch("a", "b", "c", provenance={"generator": "v1"})), assessor, pool_limit=2
    )
    result = retriever.retrieve(QUERY, CATALOGUE)
    assert assessor.received == [("a", "b")]
    assert result.identities == ("b", "a")
    assert dict(result.source_provenance) == {"generator": "v1", "assessor": "v1"}
    assert trace(result) == [
        ("generated", StageOutcome.COMPLETED, ("a", "b", "c")),
        ("limited", StageOutcome.COMPLETED, ("a", "b")),
        ("assessment", StageOutcome.COMPLETED, ("b", "a")),
    ]


def test_refined_retriever_skips_the_assessor_when_nothing_was_generated():
    assessor = Assessor(batch("a"))
    result = RefinedRetriever(Generator(batch()), assessor, pool_limit=3).retrieve(QUERY, CATALOGUE)
    assert assessor.received == []
    assert result.candidates == ()
    assert trace(result) == [
        ("generated", StageOutcome.EMPTY, ()),
        ("limited", StageOutcome.EMPTY, ()),
        ("assessment", StageOutcome.SKIPPED, None),
    ]


def test_refined_retriever_prefixes_the_snapshots_of_its_generator():
    inner = (StageSnapshot("source", StageOutcome.COMPLETED, ("a",)),)
    result = RefinedRetriever(
        Generator(batch("a", snapshots=inner)), Assessor(batch("a")), pool_limit=1
    ).retrieve(QUERY, CATALOGUE)
    assert trace(result)[0] == ("generator.source", StageOutcome.COMPLETED, ("a",))


def test_refined_retriever_requirements_merge_those_of_both_components():
    left = RepresentationRequirement("left", "policy-v1")
    right = RepresentationRequirement("right", "policy-v1")
    generator = Generator(batch())
    generator.requirements = ComponentRequirements(query=(left,))
    assessor = Assessor(batch())
    assessor.requirements = ComponentRequirements(query=(right,))
    retriever = RefinedRetriever(generator, assessor, pool_limit=1)
    assert {item.name for item in retriever.requirements.query} == {"left", "right"}


@pytest.mark.parametrize(
    "generator,assessor,limit",
    [
        (Generator(batch()), Assessor(batch()), 0),
        (object(), Assessor(batch()), 1),
        (Generator(batch()), object(), 1),
    ],
)
def test_refined_retriever_rejects_invalid_construction(generator, assessor, limit):
    with pytest.raises(ValueError):
        RefinedRetriever(generator, assessor, pool_limit=limit)


def test_refined_retriever_reports_an_invalid_requirements_attribute():
    generator = Generator(batch())
    generator.requirements = "not requirements"
    with pytest.raises(ValueError, match="generator requirements"):
        RefinedRetriever(generator, Assessor(batch()), pool_limit=1)


@pytest.mark.parametrize(
    "generated,assessed,message",
    [
        (batch("a"), RuntimeError("assessor down"), "assessor down"),
        (batch("a"), "not a batch", "assessor must return CandidateBatch"),
        (batch("a"), batch("a", "z"), "introduced candidate 'z'"),
        ("not a batch", batch("a"), "generator must return CandidateBatch"),
    ],
)
def test_refined_retriever_failures_carry_the_trace_so_far(generated, assessed, message):
    retriever = RefinedRetriever(Generator(generated), Assessor(assessed), pool_limit=5)
    with pytest.raises(StageTraceError, match=message) as error:
        retriever.retrieve(QUERY, CATALOGUE)
    assert error.value.snapshots[-1].outcome == StageOutcome.FAILED


def test_refined_retriever_prefixes_the_trace_of_a_failing_generator():
    inner = StageTraceError("source down", (StageSnapshot("source", StageOutcome.FAILED, None),))
    retriever = RefinedRetriever(Generator(inner), Assessor(batch()), pool_limit=1)
    with pytest.raises(StageTraceError, match="source down") as error:
        retriever.retrieve(QUERY, CATALOGUE)
    assert [item.path for item in error.value.snapshots] == ["generator.source"]


def test_fusion_retriever_combines_children_and_keeps_their_provenance():
    children = {
        "lexical": Generator(batch("a", "b", provenance={"index": "lex"})),
        "semantic": Generator(batch("b", "c", provenance={"index": "sem"})),
    }

    def fuse(results):
        keys = dict.fromkeys(key for item in results.values() for key in item.identities)
        return batch(*keys, provenance={"fusion": "union"})

    result = FusionRetriever(children, fuse).retrieve(QUERY, CATALOGUE)
    assert result.identities == ("a", "b", "c")
    assert dict(result.source_provenance) == {
        "children": {"lexical": {"index": "lex"}, "semantic": {"index": "sem"}},
        "fusion": "union",
    }
    assert trace(result) == [
        ("children.lexical", StageOutcome.COMPLETED, ("a", "b")),
        ("children.semantic", StageOutcome.COMPLETED, ("b", "c")),
        ("fusion", StageOutcome.COMPLETED, ("a", "b", "c")),
    ]


def test_fusion_retriever_marks_an_empty_result_as_empty():
    result = FusionRetriever({"only": Generator(batch())}, lambda results: batch()).retrieve(
        QUERY, CATALOGUE
    )
    assert trace(result) == [
        ("children.only", StageOutcome.EMPTY, ()),
        ("fusion", StageOutcome.EMPTY, ()),
    ]


@pytest.mark.parametrize(
    "children,fusion",
    [
        ({}, lambda results: batch()),
        ({"": Generator(batch())}, lambda results: batch()),
        ({"child": Generator(batch())}, "not callable"),
        ({"child": object()}, lambda results: batch()),
    ],
)
def test_fusion_retriever_rejects_invalid_construction(children, fusion):
    with pytest.raises(ValueError):
        FusionRetriever(children, fusion)


@pytest.mark.parametrize(
    "child_result,fusion,message,failed_path",
    [
        (RuntimeError("index down"), lambda r: batch(), "index down", "children.child"),
        ("not a batch", lambda r: batch(), "child must return CandidateBatch", "children.child"),
        (batch("a"), lambda r: 1 / 0, "division by zero", "fusion"),
        (batch("a"), lambda r: "not a batch", "must return CandidateBatch", "fusion"),
        (batch("a"), lambda r: batch("a", "z"), "introduced candidate 'z'", "fusion"),
    ],
)
def test_fusion_retriever_failures_name_the_failing_stage(
    child_result, fusion, message, failed_path
):
    retriever = FusionRetriever({"child": Generator(child_result)}, fusion)
    with pytest.raises(StageTraceError, match=message) as error:
        retriever.retrieve(QUERY, CATALOGUE)
    last = error.value.snapshots[-1]
    assert (last.path, last.outcome) == (failed_path, StageOutcome.FAILED)


def test_fusion_retriever_prefixes_the_trace_of_a_failing_child():
    inner = StageTraceError("source down", (StageSnapshot("source", StageOutcome.FAILED, None),))
    retriever = FusionRetriever({"child": Generator(inner)}, lambda results: batch())
    with pytest.raises(StageTraceError, match="source down") as error:
        retriever.retrieve(QUERY, CATALOGUE)
    assert [item.path for item in error.value.snapshots] == [
        "children.child.source",
        "children.child",
    ]

from unittest.mock import Mock

import pytest

from aware.evaluation import precision_at_k, recall_at_k
from aware.matching import (
    Candidate,
    CandidateBatch,
    MatchingWorkflow,
    PipelineOutcome,
    reciprocal_rank_fusion,
    rerank_stage,
    scoring_stage,
)
from aware.matching.lexical import lexical_pipeline


def test_reciprocal_preferences():
    profiles = {
        "a": ({"walk"}, {"b", "c"}),
        "b": ({"walk"}, {"a"}),
        "c": ({"walk"}, set()),
        "d": ({"walk"}, {"a"}),
    }
    workflow = MatchingWorkflow.from_scorer(
        query_id=str,
        eligible=lambda q, k, v: k in profiles[q][1] and q in v[1],
        score=lambda q, v: len(profiles[q][0] & v[0]),
    )
    assert workflow.run(profiles, "a").candidates.identities == ("b",)
    assert workflow.run(profiles, "a", excluded=["b"]).outcome == PipelineOutcome.EMPTY_RETRIEVAL


def test_inventory():
    inventory = {"old": ("pkg", (1, 9)), "fixed": ("pkg", (1, 10)), "other": ("alt", (1, 9))}
    workflow = MatchingWorkflow.from_scorer(
        query_id=lambda q: q[0],
        score=lambda q, v: 0 if q[1] == v[0] and q[2] <= v[1] < q[3] else None,
    )
    assert workflow.run(inventory, ("notice", "pkg", (1, 9), (1, 10))).candidates.identities == (
        "old",
    )


def lexical(k=2, method="idf_cosine"):
    return lexical_pipeline(
        tokenize=str.split,
        tokenizer_id="words",
        query_id=lambda q: q[0],
        query_text=lambda q: q[1],
        method=method,
        top_k=k,
    )


def test_hybrid_with_injected_model():
    def model(ctx):
        assert tuple(ctx.outputs) == ("initial", "semantic", "hybrid")
        assert "hidden" not in ctx.catalogue
        assert ctx.outputs["initial"].identities == ("cat", "kitten")
        assert ctx.outputs["semantic"].identities == ("kitten", "cat")
        assert ctx.current.candidates[0].scores["rrf"] == pytest.approx(1 / 61 + 1 / 62)
        return ["kitten", "cat"]

    api = Mock(side_effect=model)
    workflow = MatchingWorkflow(
        lexical(),
        stages={
            "semantic": scoring_stage(lambda q, v: float(v == "kitten")),
            "hybrid": reciprocal_rank_fusion("initial", "semantic"),
            "llm": rerank_stage(api),
            "limit": lambda ctx: CandidateBatch(ctx.current.candidates[:1]),
        },
    )
    result = workflow.run(
        {"kitten": "kitten", "cat": "cat", "hidden": "cat"}, ("q", "cat"), excluded=["hidden"]
    )
    assert result.candidates.identities == ("kitten",)
    assert [s.path for s in result.stage_snapshots][:5] == [
        "retrieval." + n for n in ("initial", "semantic", "hybrid", "llm", "limit")
    ]
    api.assert_called_once()


@pytest.mark.parametrize("reply", [["unknown"], ["a", "a"], [], "ab", TimeoutError("secret")])
def test_bad_response_stops_chain(reply):
    api = Mock(side_effect=reply if isinstance(reply, Exception) else None, return_value=reply)
    later = Mock()
    flow = MatchingWorkflow(
        query_id=str,
        stages={
            "retrieve": scoring_stage(lambda q, v: v),
            "api": rerank_stage(api),
            "later": later,
        },
    )
    result = flow.run({"a": 1, "b": 2}, "q")
    assert result.outcome == PipelineOutcome.EXECUTION_FAILED
    assert "api" in result.error and "secret" not in result.error
    api.assert_called_once()
    later.assert_not_called()


def test_exclusion_at_every_stage():
    flow = MatchingWorkflow(
        query_id=str, stages={"bad": lambda _: CandidateBatch((Candidate("x"),))}
    )
    assert flow.run({"x": 1}, "q", excluded=["x"]).outcome == PipelineOutcome.EXECUTION_FAILED


def test_views():
    docs = {"a": "red blue", "b": "red"}
    flow = MatchingWorkflow(lexical())
    rows = flow.run_batch(
        docs, [("1", "red"), ("2", "red"), ("3", "red")], excluded_by_id={"2": ["b"]}
    )
    assert [r.query_id for r in rows] == ["1", "2", "3"]
    assert [recall_at_k(r.candidates.identities, {"a"}, 1) for r in rows] == [0, 1, 0]
    assert rows[1].candidates.candidates[0].scores["similarity"] == pytest.approx(2**-0.5)
    assert lexical(5, "overlap").run(docs, ("1", "red")).candidates.identities == ("a", "b")
    assert flow.run_batch(docs, []) == ()
    assert len(docs) == 2
    for excluded in ({"1": ["x"]}, {"1": "a"}, {"x": []}):
        with pytest.raises(ValueError):
            flow.run_batch(docs, [("1", "red")], excluded_by_id=excluded)
    with pytest.raises(ValueError):
        flow.run_batch(docs, [("1", "red")] * 2)


def test_recall():
    for k, expected in [(1, 0.5), (2, 0.5), (3, 1), (10, 1)]:
        assert recall_at_k(["a", "x", "b"], {"a", "b"}, k) == expected
    assert recall_at_k([], {"a"}, 1) == 0
    assert recall_at_k([], None, 1) is None
    assert recall_at_k([], set(), 1) is None
    for ids, k in [(["a", "a"], 1), ([], 0), ([], True)]:
        with pytest.raises(ValueError):
            recall_at_k(ids, set(), k)


def test_precision():
    for k, expected in [(1, 1), (2, 0.5), (3, 2 / 3), (10, 0.2)]:
        assert precision_at_k(["a", "x", "b"], {"a", "b", "c"}, k) == expected
    assert precision_at_k([], {"a"}, 1) == 0
    assert precision_at_k(["a"], set(), 1) == 0
    assert precision_at_k(["a"], None, 1) is None
    for ids, k in [(["a", "a"], 1), ("ab", 1), ([" "], 1), ([], 0), ([], True)]:
        with pytest.raises(ValueError):
            precision_at_k(ids, set(), k)


def test_long_chain_with_empty_start():
    stages = {"empty": scoring_stage(lambda q, v: None)}
    stages.update({f"step{i}": lambda ctx: ctx.current for i in range(32)})
    stages["fallback"] = scoring_stage(lambda q, v: 1)
    result = MatchingWorkflow(query_id=str, stages=stages).run({"item": 0}, "query")
    assert result.candidates.identities == ("item",)
    assert sum(s.path.startswith("retrieval.") for s in result.stage_snapshots) == 34


def test_lexical_search_over_records_that_are_not_texts():
    guides = {
        "a": {"title": "Bike repair", "level": 2},
        "b": {"title": "Garden tools", "level": 1},
    }
    pipeline = lexical_pipeline(
        tokenize=lambda text: text.casefold().split(),
        tokenizer_id="title-words-v1",
        query_id=lambda q: q["id"],
        query_text=lambda q: q["text"],
        record_text=lambda guide: guide["title"],
        method="overlap",
        top_k=2,
    )
    flow = MatchingWorkflow(pipeline, eligible=lambda q, key, guide: guide["level"] <= q["level"])
    query = {"id": "q", "text": "garden repair", "level": 1}
    assert flow.run(guides, query).candidates.identities == ("b",)
    assert flow.run(guides, {**query, "level": 2}).candidates.identities == ("a", "b")

import pytest

from aware import ranking_metrics
from aware.evaluation import precision_ceiling_at_k, ranking_result


def test_relevance_coverage_and_missing_positions_are_distinct():
    metrics = ranking_metrics(
        {"a": ["x"], "b": [], "c": ["z"], "d": ["x"]},
        {"a": {"x", "y"}, "b": {"x"}, "c": None, "d": set()},
        cutoffs=(2,),
    )
    assert metrics["cases"] == 4 and metrics["empty"] == 1
    assert metrics["coverage"] == 2 / 3
    assert metrics["P@2"] == 0.5 / 3 and metrics["P@2_denominator"] == 3
    assert metrics["R@2"] == 0.5 / 2 and metrics["R@2_denominator"] == 2
    missing = ranking_metrics({"q": []}, {"q": None})
    assert missing["P@1"] is None and missing["R@5_denominator"] == 0


def test_compare_retrieval_pool_with_final_selection():
    pool = ["z", "x", "y"]
    labels = {"x", "y", "a"}
    assert precision_ceiling_at_k(pool, labels, 2) == 1
    assert precision_ceiling_at_k(pool, None, 2) is None
    assert ranking_result("q", pool, labels, cutoffs=(2,)).metrics == {"P@2": 0.5, "R@2": 1 / 3}


@pytest.mark.parametrize("cutoffs", [(), (2, 2), (0,), (False,)])
def test_bad_ranks(cutoffs):
    with pytest.raises(ValueError):
        ranking_metrics({"q": []}, {"q": None}, cutoffs=cutoffs)


def test_missing_questions_cannot_disappear_from_the_mean():
    with pytest.raises(ValueError, match="same"):
        ranking_metrics({"q": []}, {"q": set(), "missing": {"a"}})

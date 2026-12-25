import pytest

from aware import MatchingWorkflow, index_records
from aware.matching import reciprocal_rank_fusion, rerank_stage, scoring_stage


def test_plain_search_without_a_model():
    flow = MatchingWorkflow.lexical()
    guides = {"bike": "Bike repair", "garden": "Garden guide"}
    assert flow.search(guides, "BIKE") == ("bike",)
    assert flow.search(guides, "missing") == ()
    assert flow.search(guides, "repair", excluded=["bike"]) == ()


def test_structured_inputs_and_independent_extensions():
    records = index_records(
        (
            {"id": key, "office": office, "title": title}
            for key, office, title in (
                ("a", "London", "maps"),
                ("b", "London", "directions"),
                ("c", "York", "maps"),
            )
        ),
        key=lambda row: row["id"],
    )
    base = MatchingWorkflow.lexical(
        record_text=lambda row: row["title"],
        query_text=lambda q: q["text"],
        query_id=lambda q: q["id"],
        eligible=lambda q, key, row: q["office"] == row["office"],
    )
    query = {"text": "maps", "office": "London", "id": "request-1"}

    def recommend(text, row):
        assert text == "maps" and row["office"] == "London"
        return 1 if row["title"] == "directions" else 0

    extended = (
        base.then("related", scoring_stage(recommend))
        .then("combined", reciprocal_rank_fusion("initial", "related"))
        .then("reverse", rerank_stage(lambda ctx: ctx.current.identities[::-1]))
    )
    assert extended.search(records, query) == ("b", "a")
    assert base.search(records, query) == ("a",)
    assert extended.run_batch(records, [query])[0].query_id == "request-1"
    with pytest.raises(ValueError):
        extended.then("combined", scoring_stage(recommend))
    with pytest.raises(ValueError):
        base.then("initial", scoring_stage(recommend))


def test_custom_scorer_can_be_extended_and_a_failed_stage_is_visible():
    flow = MatchingWorkflow.from_scorer(query_id=str, score=lambda q, r: 1)
    records = {"a": "x", "b": "y"}
    broken = flow.then("model", rerank_stage(lambda ctx: ["unknown"]))
    with pytest.raises(RuntimeError, match="model"):
        broken.search(records, "query")
    assert flow.search(records, "query") == ("a", "b")


@pytest.mark.parametrize("ids", [["same", "same"], [" "], [1]])
def test_index_rejects_bad_ids(ids):
    with pytest.raises(ValueError):
        index_records(ids, key=lambda row: row)

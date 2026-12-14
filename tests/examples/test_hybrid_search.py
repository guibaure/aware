from examples.hybrid_search import hybrid_search


def test_hybrid_shortlist():
    def rank(query, items):
        assert query == "bike"
        assert set(items) == {"a", "b"}
        return ["b", "a"]

    flow = hybrid_search(lambda q, v: float("bicycle" in v), rank, pool_size=1)
    result = flow.run({"a": "bike maintenance", "b": "bicycle", "c": "cake"}, "bike")
    assert result.candidates.identities == ("b", "a")

"""Hybrid search with caller-supplied semantic scores and a ranking client."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import cast

from aware.matching import (
    MatchContext,
    MatchingWorkflow,
    reciprocal_rank_fusion,
    rerank_stage,
    scoring_stage,
)
from aware.matching.lexical import lexical_pipeline


def hybrid_search(
    similarity: Callable[[str, str], float],
    rank: Callable[[str, Mapping[str, str]], Sequence[str]],
    *,
    pool_size: int = 10,
) -> MatchingWorkflow:
    """Each search supplies up to pool_size records to the fusion step."""
    lexical = lexical_pipeline(
        tokenize=lambda s: s.casefold().split(),
        tokenizer_id="casefold-split-v1",
        query_id=str,
        query_text=str,
        method="idf_cosine",
        top_k=pool_size,
    )

    def reorder(ctx: MatchContext) -> Sequence[str]:
        shortlist = {key: cast(str, ctx.catalogue[key]) for key in ctx.current.identities}
        return rank(str(ctx.query), shortlist)

    return MatchingWorkflow(
        lexical,
        stages={
            "semantic": scoring_stage(lambda q, v: similarity(str(q), str(v)), top_k=pool_size),
            "hybrid": reciprocal_rank_fusion("initial", "semantic"),
            "model": rerank_stage(reorder),
        },
    )


if __name__ == "__main__":
    # Stand-ins for local embeddings and an external model, with no network calls.
    flow = hybrid_search(
        lambda q, text: float("bicycle" in text),
        lambda q, items: sorted(items, key=lambda k: len(items[k])),
        pool_size=1,
    )
    result = flow.run(
        {"a": "bike maintenance guide", "b": "bicycle repair", "c": "cooking"}, "bike"
    )
    print(result.candidates.identities)

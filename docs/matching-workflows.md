# Matching arbitrary records

Use a mapping of stable string IDs to application objects. The query and the
records can have different types. The application supplies identity, eligibility
and scoring. The workflow applies hard exclusions before preparing any catalogue.

## A structured comparison

This fictional inventory uses pairs of integers for versions and a half-open
interval. Real catalogues need the appropriate ecosystem's version comparator.

```python
from aware.matching import MatchingWorkflow

inventory = {"host-1": ("demo", (1, 9)), "host-2": ("demo", (1, 10))}
notice = {"id": "test", "package": "demo", "start": (1, 8), "fixed": (1, 10)}
flow = MatchingWorkflow.from_scorer(
    query_id=lambda q: q["id"],
    eligible=lambda q, key, item: q["package"] == item[0],
    score=lambda q, item: 1 if q["start"] <= item[1] < q["fixed"] else None,
)
assert flow.run(inventory, notice).candidates.identities == ("host-1",)
```

For reciprocal recommendations, check both people's preferences before scoring
shared interests. The application owns the meaning of eligibility.

```python
from aware.matching import MatchingWorkflow

profiles = {
    "a": ({"cycling"}, {"b", "c"}),
    "b": ({"cycling"}, {"a"}),
    "c": ({"cycling"}, set()),
}
flow = MatchingWorkflow.from_scorer(
    query_id=str,
    eligible=lambda q, k, v: k in profiles[q][1] and q in v[1],
    score=lambda q, v: len(profiles[q][0] & v[0]),
)
assert flow.run(profiles, "a").candidates.identities == ("b",)
```

Scores sort in descending order with ascending ID as the tie-breaker.
Zero is a valid score. Returning `None` skips the record in that scoring stage.
Use `eligible` or `excluded` for hard constraints that all stages must respect.

## Compose as many stages as needed

```python
from aware.matching import (
    MatchingWorkflow,
    reciprocal_rank_fusion,
    rerank_stage,
    scoring_stage,
)


def make_flow(lexical, semantic, rank_client):
    return MatchingWorkflow(
        query_id=str,
        stages={
            "words": scoring_stage(lexical, top_k=20),
            "meaning": scoring_stage(semantic, top_k=20),
            "combined": reciprocal_rank_fusion("words", "meaning"),
            "model": rerank_stage(rank_client),
        },
    )
```

Each stage is a synchronous function from `MatchContext` to `CandidateBatch`.
Stages run in mapping order, even after an empty ranking so a fallback can run.
Read `ctx.query`, `ctx.query_id`, the eligible `ctx.catalogue`, `ctx.current`
and named `ctx.outputs`. Treat application objects as immutable. Scoring scans
the eligible catalogue afresh. For a refinement, work on `ctx.current.candidates`
only. A custom stage can instead query an index or batch an embedding request.
Any returned ID outside the eligible view fails the chain.

Fusion sums 1 / (60 + rank) over the named lists, starting at rank 1.
A reranking client returns a permutation of the current IDs. The wrapper skips
empty lists and rejects omissions, duplicates and unknown IDs. Inspect
`result.outcome`, `result.error` and `result.stage_snapshots` before using results.
A failed callback stops that query and records the stage name and exception type.

Use an existing pipeline as the first positional argument to reuse its
preparation and retriever. The first output is then called `initial` and the
query is the projected source. New stages run before the pipeline's existing
matcher and reranker. For example, run
`uv run python -m aware.examples.hybrid` or import
[hybrid_search](../src/aware/examples/hybrid.py). Supply a semantic similarity
function and a client accepting the query and a shortlist mapping IDs to text.
The demo uses deterministic substitutes and makes no network requests.

### Operational boundaries

Callbacks run directly in the caller's process. Configure timeouts, validate
model responses, protect credentials and send only authorised fields. Calling
the workflow again repeats callbacks. For approval, conditional branches,
checkpointing or recovery of billable calls, use the existing
[WorkflowRunner](architecture.md) with separate external-effect tools around
the relevant steps. Stage snapshots alone do not provide durable execution.

Use `run_batch(catalogue, queries, excluded_by_id=...)` for independent queries
with unique IDs. Each distinct exclusion set prepares one catalogue. Results
follow input order. For preparation that depends on the entire batch, use
`Pipeline.run_batch` directly. No labels are needed for either path.

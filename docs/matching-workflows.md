# Matching arbitrary records

For a first working example, see [Match records from your application](matching-quickstart.md).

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
`uv run python -m examples.hybrid_search`, or copy
[hybrid_search](../examples/hybrid_search.py). Supply a semantic similarity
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

## Optional embedding and chat APIs

The [HTTP adapter](../src/aware/matching/model_api.py) uses the standard library.
It supports OpenAI-compatible endpoints for embeddings and chat completions
with JSON object output. Choose a trusted base URL including the API prefix
(e.g. `https://api.openai.com/v1`). HTTPS is required except on loopback.
Set the environment variables in your application or secret manager.

```python
import os

from aware.matching.model_api import ModelAPI, model_workflow
from aware.matching import PipelineOutcome

client = ModelAPI(os.environ["MODEL_BASE_URL"], os.environ["MODEL_API_KEY"], timeout=30)
flow = model_workflow(
    client,
    embedding_model=os.environ["EMBEDDING_MODEL"],
    ranking_model=os.environ["RANKING_MODEL"],
    pool_size=5,
    batch_size=32,
)
result = flow.run({"a": "bicycle repair", "b": "bike maintenance"}, "repair bike")
if result.outcome == PipelineOutcome.EXECUTION_FAILED:
    raise RuntimeError(result.error)
print(result.candidates.identities)
```

On a cold cache, running this example sends the query and all eligible texts to the embedding
provider on each search. Each batch contains up to 32 texts including the
query in the first batch. Use a smaller batch for large texts and check the
provider's token limits. The chat model receives the query and up to twice
the pool size in fused documents, identified by position. Its output changes
the order while the scores retain their fusion values. An empty catalogue
causes no requests. The timeout applies to socket operations. Calls can incur
charges and have no automatic retries.

### Search records that are not texts

Queries and records can be objects of any type. Supply functions that return their
text. Rules in `eligible` can read every other field.

```python
guides = {
    "a": {"title": "Bicycle repair", "language": "en"},
    "b": {"title": "Réparer un vélo", "language": "fr"},
}
flow = model_workflow(
    client,
    embedding_model=os.environ["EMBEDDING_MODEL"],
    query_id=lambda request: request["id"],
    query_text=lambda request: request["text"],
    record_text=lambda guide: guide["title"],
    eligible=lambda request, key, guide: guide["language"] == request["language"],
)
result = flow.run(guides, {"id": "request-1", "text": "repair bike", "language": "en"})
```

The provider receives only what `query_text` and `record_text` return. The lexical
pipeline, `semantic_stage` and `client.reranker` accept the same two functions.

### Search the Lean example

To search the Lean example, import `load_pilot, pipeline` from
`examples.math_results_pilot.pilot`, pass `initial=pipeline(True)` to
`model_workflow` and supply the following inputs. The initial pipeline uses
its own limit of 50. Only use a provider authorised to process these texts.

```python
from examples.math_results_pilot.pilot import DATA, load_pilot, pipeline

flow = model_workflow(
    client,
    initial=pipeline(True),
    embedding_model=os.environ["EMBEDDING_MODEL"],
    ranking_model=os.environ["RANKING_MODEL"],
)
pilot = load_pilot(DATA)
problem = pilot.problems["math-001"]
result = flow.run(
    {k: row["formal_type"] for k, row in pilot.results.items()},
    (problem["id"], problem["query"]["formal_statement"]),
    excluded=problem["candidate_exclusions"],
)
```

For another provider, use `semantic_stage(embed, top_k=5)` with a callable
returning one vector per input text in order, or use `client.reranker(model)`
independently in any workflow. `client.chat(model, messages)` sends a conversation of
your own, as the [theorem agent](../examples/theorem_agent/README.md) does.

## Persisting records and document embeddings

By default `model_workflow` first checks SQLite for both queries and documents.
The file defaults to `~/.cache/aware/embeddings.sqlite3`. Set `AWARE_EMBEDDING_CACHE`
to a per-tenant file or supply a store explicitly. Use `cache_queries=False` to
skip query caching or `cache=False` to bypass the store entirely. A caller may also use
the vector cache with an existing in-memory catalogue. For example, using the
client and environment variables above, omit the chat model for fusion only.

```python
from aware.matching.catalogue import SQLiteCatalogue

store = SQLiteCatalogue("search.sqlite3")
store.upsert({"a": "bike", "b": "bicycle"}, metadata={"a": {"category": "sport"}})
flow = model_workflow(client, embedding_model=os.environ["EMBEDDING_MODEL"], store=store)
result = flow.run(store.documents(), "repair bike")
```

Upsert replaces the supplied rows and their JSON metadata. Other rows remain.
Read a record's metadata with `store.metadata("a")`. Only the text projection
feeds lexical search and embeddings. Apply eligibility before retrieval.
Keep separate files for different tenants and protect them as sensitive data.
SQLite stores unencrypted records and normalised binary vectors.

Each search looks up document vectors by SHA-256 of exact text within the
endpoint, model, revision and vector format. Identical texts retain distinct
record IDs. Only unique misses go to POST /embeddings. A warm cache needs no embedding request. Valid document vectors are saved together
after dimension checks. Concurrent cold searches can duplicate API work.
Change `revision` when a provider changes weights behind the same model name.
Unused vectors remain until `store.clear_vectors()` clears all vector spaces.
An optional chat reranker still makes a separate request per nonempty shortlist.

Cosine search scans all eligible vectors in memory. For larger deployments,
measure latency and memory before choosing an approximate index or a server
such as PostgreSQL with pgvector. The default math CLI stays lexical and offline.

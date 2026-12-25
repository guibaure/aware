# Match records from your application

AWARE treats your data as records with stable string IDs. Start with a text search.
Add application rules only where they carry meaning, then add a model stage if it
improves results on labelled examples.

## Start with a few lines

```python
from aware import MatchingWorkflow, index_records

guides = index_records(
    [
        {"id": "guide-1", "title": "Bicycle repair", "tags": {"cycling", "repair"}},
        {"id": "guide-2", "title": "Garden tools", "tags": {"gardening"}},
    ],
    key=lambda row: row["id"],
)
flow = MatchingWorkflow.lexical(
    record_text=lambda row: f"{row['title']} {' '.join(sorted(row['tags']))}",
    query_text=lambda request: request["text"],
    eligible=lambda request, key, guide: not guide["tags"].isdisjoint(request["tags"]),
)
ids = flow.search(guides, {"text": "repair a bicycle", "tags": {"cycling"}})
print(ids)
```

`index_records` rejects blank or duplicate IDs instead of losing records. The query
and each record can have any Python shape. `query_text` and `record_text` tell AWARE
what text to search. `eligible` applies hard rules before a stage prepares its data.
The built-in search uses case-insensitive words. Set `method="overlap"` for a simple
shared-word count or supply `tokenize` and `tokenizer_id` for application-specific
terms.

## Add a model one stage at a time

```python
import os

from aware import ModelAPI, MatchingWorkflow
from aware.matching import reciprocal_rank_fusion

embedder = ModelAPI(os.environ["EMBEDDING_BASE_URL"], os.environ.get("EMBEDDING_API_KEY", ""))
ranker = ModelAPI(os.environ["CHAT_BASE_URL"], os.environ.get("CHAT_API_KEY", ""))


def description(row):
    return row["description"]


flow = (
    MatchingWorkflow.lexical(
        record_text=description,
        query_text=lambda request: request["text"],
        eligible=lambda request, key, item: item["language"] == request["language"],
    )
    .then("semantic", embedder.semantic("embedding-model", top_k=20, record_text=description))
    .then("hybrid", reciprocal_rank_fusion("initial", "semantic"))
    .then("model", ranker.reranker("chat-model", limit=10, record_text=description))
)
```

Later stages receive the text of the query, but whole records. Pass `record_text` to
each model stage to choose the text that its provider receives.

The embedding provider and chat provider can differ. Embeddings use the SQLite
cache by default. Change the model revision when its weights or preprocessing
change. The chat model receives the query and at most ten candidates. Remaining
records preserve their previous order. Use `model_workflow` for the same common
lexical, semantic and hybrid stages in one call.

## Measure the result

Keep relevance labels out of the workflow. Give the evaluator each query's ranked
IDs and its known relevant IDs:

```python
from aware import ranking_metrics

request = {"text": "repair a bicycle", "tags": {"cycling"}}
scores = ranking_metrics(
    {"request-1": flow.search(guides, request)},
    {"request-1": {"guide-1"}},
    cutoffs=(1, 5, 10),
)
```

The result includes precision, recall, their labelled query counts, empty results
and reference coverage. Use `None` for an unknown reference. `precision_ceiling_at_k`
shows the best precision possible after retrieval and before a reranker selects from
that pool. This separates retrieval limits from ranking quality.

`flow.run(...)` returns scores and stage snapshots for a detailed trace. `search`
returns ranked IDs and raises when a stage fails. Use `run_batch` for independent
queries with the same catalogue. Persist a workflow that may make billable calls
inside `WorkflowRunner` when it needs checkpoints, approvals or recovery.

The [Math Results Pilot](../examples/math_results_pilot/README.md) shows a full
dataset-backed evaluation. The [Theorem Agent](../examples/theorem_agent/README.md)
adds an LLM search loop, saved runs, human review and comparisons against lexical
and embedding baselines.

# AWARE

[![CI](https://github.com/guibaure/aware/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/guibaure/aware/actions/workflows/ci.yml)
![Python 3.11–3.15](https://img.shields.io/badge/python-3.11%E2%80%933.15-blue)
[![MIT licence](https://img.shields.io/badge/licence-MIT-green.svg)](LICENSE)

**Agentic Workflow Automation, Recovery & Evaluation**

AWARE is a Python library for building tool-using workflows, controlling external actions, recovering interrupted runs, and measuring outcomes. It has no runtime dependencies. The API is in alpha and may change before the first release.

## What it provides

- **Workflow execution** — Declare steps, branches and reusable subworkflows, or let an agent driver choose a tool.
- **Action controls** — Set tools to automatic, approval-required or forbidden. Tools with external effects require an explicit policy.
- **Recovery** — Checkpoint every workflow transition in SQLite or a supplied store. Resolve uncertain external effects without silently replaying them.
- **Benchmark campaigns** — Evaluate named configurations on the same cases. Persist results, resume completed cases, compare baselines and check deployment bounds.
- **Composable matching** — Combine lexical, semantic, hybrid and model-backed stages over application records. Keep domain rules in the application and store reusable embeddings in SQLite when needed.

## Install

AWARE requires Python 3.11 or later. Install from a checkout:

```console
pip install .
```

To work on AWARE itself, follow the [contributing guide](CONTRIBUTING.md).

## Quick start

### Run a workflow with an approval

This workflow drafts a reply, then waits for a person before it sends it. The run is saved in SQLite, so another process can resume it:

```python
from aware import (
    ActionPolicy,
    SQLiteRunStore,
    Step,
    WorkflowDefinition,
    WorkflowRunner,
    WorkflowTool,
)


def draft(state, key):
    return {**state, "reply": f"Thank you, {state['customer']}."}


def send(state, key):
    # Pass the key to the real service, so that it can ignore a repeated request.
    return {**state, "sent": True}


runner = WorkflowRunner(
    {
        "draft": WorkflowTool("draft", draft),
        "send": WorkflowTool("send", send, external_effect=True),
    },
    SQLiteRunStore("runs.sqlite3"),
    definition=WorkflowDefinition(
        "reply-v1",
        (Step("write", "draft", "deliver"), Step("deliver", "send")),
        start="write",
    ),
    policies={"send": ActionPolicy.APPROVAL},
)

run = runner.start({"customer": "Ada"})
print(run.status, run.pending_tool)  # awaiting_approval send

run = runner.resume(run.run_id, approve=True)
print(run.status, run.state["sent"])  # completed True
```

### Match records

Create a matching workflow from application scoring and eligibility functions:

```python
from aware.matching import MatchingWorkflow

catalogue = {
    "guide-1": {"title": "Bicycle repair", "tags": {"cycling", "repair"}},
    "guide-2": {"title": "Garden tools", "tags": {"gardening"}},
}
query = {"id": "request-1", "tags": {"cycling", "repair"}}

workflow = MatchingWorkflow.from_scorer(
    query_id=lambda value: value["id"],
    eligible=lambda request, key, item: bool(request["tags"] & item["tags"]),
    score=lambda request, item: len(request["tags"] & item["tags"]),
)
result = workflow.run(catalogue, query)
print(result.candidates.identities)  # ('guide-1',)
```

The matching workflow supports any number of ordered search, fusion, filter and rerank stages. Embedding and LLM API calls are injected as ordinary Python callbacks. The optional HTTP adapter uses OpenAI-compatible endpoints and SQLite-backed vector caching. It adds no runtime dependency.

## Examples

The [examples folder](examples/README.md) holds four, from a document review with simulated approval to a measured retrieval benchmark on 50 Lean theorems.

## Evaluation and benchmarking

- Use `EvaluationCase`, evaluators and metrics for reference-based quality measurements.
- Use `BenchmarkRunner` to compare configurations, persist case results and resume interrupted campaigns.
- Use `compare_baseline`, `paired_comparison` and `validate_predeployment` to assess a candidate workflow.

The complete [testing, benchmarking and evaluation guide](docs/testing-and-evaluation.md) explains the APIs and their limits. The [Math Results Pilot report](examples/math_results_pilot/results/performance.json) records actual Recall@K measurements, local embedding model details, cache calls and timings.

## Project documents

- [Architecture](docs/architecture.md)
- [Testing, benchmarking and evaluation](docs/testing-and-evaluation.md)
- [Matching workflows](docs/matching-workflows.md)
- [Contributing](CONTRIBUTING.md) and [code of conduct](CODE_OF_CONDUCT.md)
- [Security policy](SECURITY.md)
- [Changelog](CHANGELOG.md)

## Licence

AWARE's library code uses the [MIT licence](LICENSE). The Math Results Pilot includes third-party source material with component-specific terms. See [the dataset card](examples/math_results_pilot/data/README.md) and `sources.json` before redistributing corpus files. The library licence does not relicense the dataset.

# AWARE

[![CI](https://github.com/guibaure/aware/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/guibaure/aware/actions/workflows/ci.yml)
![Python 3.11–3.15](https://img.shields.io/badge/python-3.11%E2%80%933.15-blue)
[![MIT licence](https://img.shields.io/badge/licence-MIT-green.svg)](LICENSE)

**Agentic Workflow Automation, Recovery & Evaluation**

AWARE is a Python library for building tool-using workflows, controlling external actions, recovering interrupted runs, and measuring outcomes. It has no runtime dependencies. The API is in alpha and may change before the first release.

[Run the durable single-agent and team examples](docs/durable-execution.md) with a simulated model, then evaluate saved outputs without a model connection. The guide covers recovery guarantees, worker configuration and current limitations.

## What it provides

- **Workflow execution** — Declare steps, branches and reusable subworkflows, or let an agent driver choose a tool.
- **Action controls** — Set tools to automatic, approval-required or forbidden, always or according to the state of the run. Tools with external effects require an explicit policy. A reviewer can edit the state while approving.
- **Recovery** — Checkpoint every workflow transition in SQLite or a supplied store. Retry a failed step from the last checkpoint. Resolve uncertain external effects without silently replaying them.
- **Durable agents** — Journal each model call, delegate to child agents with their own context and budget, and run them locally or on workers.
- **Benchmark campaigns** — Evaluate named configurations on the same cases. Persist results, resume completed cases, compare baselines and check deployment bounds.
- **Composable matching** — Combine lexical, semantic, hybrid and model-backed stages over application records of any type. Keep domain rules in the application and store reusable embeddings in SQLite when needed.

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
    ObjectiveSpec,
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
        objective=ObjectiveSpec("reply-v1", {"names the customer": "names-customer-v1"}),
    ),
    policies={"send": ActionPolicy.APPROVAL},
    rules={"names-customer-v1": lambda state, observations: state["customer"] in state["reply"]},
)

run = runner.start({"customer": "Ada"})
print(run.status, run.pending_tool)  # awaiting_approval send

run = runner.resume(run.run_id, approve=True)
print(run.status, run.state["sent"])  # completed True
print(run.acceptance.verdict)  # satisfied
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

## Try it on the maths dataset

The [Math Results Pilot](examples/math_results_pilot/README.md) holds 50 formal theorems and 882 Lean declarations. For each theorem, AWARE ranks the declarations, and the evaluation counts those that its proof really cites. You need [uv](https://docs.astral.sh/uv/) and [Git LFS](https://git-lfs.com/):

```console
git clone https://github.com/guibaure/aware.git
cd aware
git lfs pull
uv sync
```

Search the declarations for one theorem:

```console
uv run python -m examples.math_results_pilot.pilot --problem math-001 --top-k 5
```

Evaluate the two lexical rankings, then the semantic and hybrid ones, on all 50 theorems. The second command reads the committed embeddings, so it calls no model:

```console
uv run python -m examples.math_results_pilot.pilot
uv run python -m examples.math_results_pilot.run_benchmark --offline
```

These commands give the following results. Recall@K is the share of the cited declarations found in the first K, averaged over the theorems:

| Ranking | Recall@1 | Recall@10 | Recall@50 |
| --- | ---: | ---: | ---: |
| Shared identifiers | 12.22% | 25.36% | 32.45% |
| IDF cosine | 12.61% | 28.81% | **41.38%** |
| Semantic, with MiniLM embeddings | **12.98%** | 25.26% | 34.30% |
| Hybrid, IDF and semantic fused | 12.72% | **29.96%** | 39.54% |
| *Best possible ranking* | *16.53%* | *64.41%* | *89.01%* |

No ranking can reach 100%, because a proof can cite more than K declarations: 12 theorems cite more than 50. On a machine with two CPUs, the hybrid run took 35.8 seconds when it had to embed the 836 texts, and 3.1 seconds with the cached embeddings. The [report](examples/math_results_pilot/results/performance.json) records the method, the model, the timings and a digest of each ranking.

None of these rankings uses an LLM. The [theorem agent](examples/theorem_agent/README.md) puts one beside them: name a model in a `.env` file, compare its precision and recall with those above, and review each suggestion with its reason, its evidence and rule checks. Choosing from IDF's first 50 declarations, `gpt-6-luna` reaches a Recall@10 of 40.05%. Searching by itself, it reaches 37.34%.

## Examples

The [examples folder](examples/README.md) also holds a document review with simulated approval, a hybrid search and a casting benchmark.

## Evaluation and benchmarking

- Use `EvaluationCase`, evaluators and metrics for reference-based quality measurements.
- Use `BenchmarkRunner` to compare configurations, persist case results and resume interrupted campaigns.
- Use `compare_baseline`, `paired_comparison` and `validate_predeployment` to assess a candidate workflow.

The complete [testing, benchmarking and evaluation guide](docs/testing-and-evaluation.md) explains the APIs and their limits.

## Project documents

- [Architecture](docs/architecture.md)
- [Durable execution](docs/durable-execution.md)
- [Testing, benchmarking and evaluation](docs/testing-and-evaluation.md)
- [Matching workflows](docs/matching-workflows.md)
- [Matching quick start](docs/matching-quickstart.md)
- [Contributing](CONTRIBUTING.md) and [code of conduct](CODE_OF_CONDUCT.md)
- [Security policy](SECURITY.md)
- [Changelog](CHANGELOG.md)

## Licence

AWARE's library code uses the [MIT licence](LICENSE). The Math Results Pilot includes third-party source material with component-specific terms. See [the dataset card](examples/math_results_pilot/data/README.md) and `sources.json` before redistributing corpus files. The library licence does not relicense the dataset.

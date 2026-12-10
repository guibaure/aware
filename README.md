# AWARE

**A**gentic **W**orkflow **A**utomation, **R**ecovery & **E**valuation

AWARE is a small Python library for running agent-style workflows locally, with the
safeguards that real actions need, and for measuring them reproducibly. It has no
runtime dependencies and keeps every checkpoint in SQLite or in a store you provide.

> **Status:** alpha (`0.1.0`). The public API may change before a first release.

## What it does

- **Automation.** Describe a workflow as steps, branches and reusable subworkflows,
  or let an agent driver choose the next tool. A step limit stops runaway loops.
- **Explicit action policy.** Each tool is `AUTOMATIC`, `APPROVAL` or `FORBIDDEN`. A tool
  declared with `external_effect=True` is forbidden until you set a policy for it.
- **Recovery.** Every transition is checkpointed with its event in one transaction.
  A run waiting for approval survives a restart. If a process dies while an external
  effect is running, the run is marked `uncertain` and nothing repeats the effect until
  you resolve it. Each effect receives a stable idempotency key.
- **Evaluation.** Run the same cases through several configurations, aggregate
  metrics, compare against a baseline, and check explicit bounds before deployment.
  An interrupted campaign resumes without re-running completed cases.
- **Matching.** A pipeline of preparation, retrieval, matching and reranking, where
  each stage reports its outcome, candidates and timing.

## Installation

AWARE is not published on PyPI yet. Install it from source with Python 3.10 or later:

```console
git clone https://github.com/guibaure/aware.git
cd aware
pip install .
```

## Quick start

A workflow that adds tax, then sends the result only after a person approves it:

```python
from tempfile import TemporaryDirectory

from aware import (
    ActionPolicy,
    SQLiteRunStore,
    Step,
    WorkflowDefinition,
    WorkflowRunner,
    WorkflowTool,
)

definition = WorkflowDefinition(
    "invoice-v1",
    (Step("price", "add_tax", "send"), Step("send", "send")),
    start="price",
)
tools = {
    "add_tax": WorkflowTool("add_tax", lambda state, key: {**state, "total": state["net"] * 1.2}),
    "send": WorkflowTool("send", lambda state, key: {**state, "sent": True}, external_effect=True),
}


def make_runner(store):
    return WorkflowRunner(
        tools, store, definition=definition, policies={"send": ActionPolicy.APPROVAL}
    )


with TemporaryDirectory() as directory:
    store = SQLiteRunStore(f"{directory}/runs.sqlite3")
    first = make_runner(store).start({"net": 100}, run_id="invoice-1")
    print(first.status, first.pending_tool)

    # A new process can pick the run up from the store and approve it.
    done = make_runner(store).resume("invoice-1", approve=True)
    print(done.status, done.state)
```

```text
awaiting_approval send
completed {'net': 100, 'total': 120.0, 'sent': True}
```

`start` stops at the `send` step because its policy is `APPROVAL`. `resume` with
`approve=True` runs it; `approve=False` ends the run as `rejected`.

### Run statuses

| Status | Meaning | How to continue |
|---|---|---|
| `completed` | The workflow reached its end. | Nothing to do. |
| `awaiting_approval` | A tool with the `APPROVAL` policy is waiting. | `resume(run_id, approve=True or False)` |
| `uncertain` | An external effect may or may not have happened. | `resume(run_id, resolution="retry")` or `resume(run_id, resolution="completed", completed_state=...)` |
| `rejected` | A person refused the pending action. | Final. |
| `forbidden` | The policy for the tool is `FORBIDDEN`. | Final. Change the policy and start a new run. |
| `failed` | A tool, selector or driver raised an error. | Final. `RunResult.error` has the cause. |
| `limit_reached` | The run used all `max_steps` (default 32). | Final. |

## Benchmarks

Compare configurations on the same cases. Results are stored, so rerunning a
campaign reuses completed cases:

```python
from tempfile import TemporaryDirectory

from aware import SQLiteBenchmarkStore
from aware.benchmark import BenchmarkRunner
from aware.evaluation import EvaluationCase, EvaluationResult, binary_metrics

cases = [
    EvaluationCase("high", {"score": 1}, True, reference_available=True),
    EvaluationCase("low", {"score": 0}, False, reference_available=True),
]

with TemporaryDirectory() as directory:
    runner = BenchmarkRunner(
        SQLiteBenchmarkStore(f"{directory}/benchmark.sqlite3"),
        dataset_id="scores-v1",
        workflow_id="threshold-v1",
        evaluator_id="binary-v1",
        execute=lambda config, value: value["score"] >= config["threshold"],
        evaluate=lambda case, output: EvaluationResult(case.case_id, "completed", output),
        aggregate=binary_metrics,
    )
    report = runner.run(
        "campaign-1", cases, {"strict": {"threshold": 1}, "lenient": {"threshold": 0}}
    )
    print({name: metrics["accuracy"] for name, metrics in report.metrics.items()})
```

```text
{'strict': 1.0, 'lenient': 0.5}
```

`compare_baseline` refuses to compare reports whose dataset, cases, workflow or
evaluator differ. `validate_predeployment` requires explicit minimum or maximum values
and fails on a missing or undefined metric. If a case is interrupted mid-execution, the
next run raises until you call `BenchmarkRunner.resolve_uncertain` with a verified result
or an explicit retry.

## Matching pipelines

Build an ordered sequence of searches, filters, fusions and model calls with
[MatchingWorkflow](docs/matching-workflows.md). Run the offline example with
`uv run python -m aware.examples.hybrid`.

`aware.matching` runs a query batch against a catalogue through registered components:
preparation, a retriever, an optional matcher and an optional reranker. Every query gets
a `PipelineResult` that records the outcome of each stage. A component that fails while a
query runs produces a result with its failure stage instead of an exception. `RefinedRetriever` and `FusionRetriever` combine
retrievers. See `src/aware/examples/document_review.py` for a complete example.

## Examples

```console
python -m aware.examples.document_review
```

The document review example classifies documents with a matching pipeline, routes them
through a branch and a subworkflow, simulates the approval of a publication, and
benchmarks the result. `aware.examples.casting` scores casting briefs against director
labels with an injected predictor.

Try the [Lean proof dependency example](docs/math-pilot.md) to compare two retrieval methods
on 50 Mathlib and PFR statements against 882 versioned candidates.

## Documentation

- [Architecture](docs/architecture.md): modules, persistence, recovery and evaluation.
- [Contributing](CONTRIBUTING.md): development setup and conventions.
- [Security](SECURITY.md): how to report a vulnerability.
- [Changelog](CHANGELOG.md)

## Development

This project uses [uv](https://docs.astral.sh/uv/).

```console
uv sync
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest --cov
```

The suite runs on Python 3.10 to 3.14 in CI and fails below 85 % coverage.

## Licence

[MIT](LICENSE)

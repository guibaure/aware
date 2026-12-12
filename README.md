# AWARE

[![CI](https://github.com/guibaure/aware/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/guibaure/aware/actions/workflows/ci.yml)
![Python 3.11–3.15](https://img.shields.io/badge/python-3.11%E2%80%933.15-blue)
[![MIT licence](https://img.shields.io/badge/licence-MIT-green.svg)](LICENSE)

**Agentic Workflow Automation, Recovery & Evaluation**

AWARE is a Python library for building tool-using workflows, controlling external actions, recovering interrupted runs, and measuring outcomes. Its core has no runtime dependencies. The stable public API is in alpha and may change before the first release.

## What it provides

- **Workflow execution** — Declare steps, branches and reusable subworkflows, or let an agent driver choose a tool.
- **Action controls** — Set tools to automatic, approval-required or forbidden. Tools with external effects require an explicit policy.
- **Recovery** — Checkpoint every workflow transition in SQLite or a supplied store. Resolve uncertain external effects without silently replaying them.
- **Benchmark campaigns** — Evaluate named configurations on the same cases. Persist results, resume completed cases, compare baselines and check deployment bounds.
- **Composable matching** — Combine lexical, semantic, hybrid and model-backed stages over application records. Keep domain rules in the application and store reusable embeddings in SQLite when needed.

## Install

AWARE requires Python 3.11 or later. Install from a checkout:

~~~console
pip install .
~~~

For development, tests and checks, use uv:

~~~console
uv sync --locked
~~~

## Quick start

Create a matching workflow from application scoring and eligibility functions:

~~~python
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
print(result.candidates.identities)
~~~

The matching workflow supports any number of ordered search, fusion, filter and rerank stages. Embedding and LLM API calls are injected as ordinary Python callbacks. The optional HTTP adapter uses OpenAI-compatible endpoints and SQLite-backed vector caching. It does not add a core runtime dependency.

## Examples

| Example | What it demonstrates |
| --- | --- |
| [Math Results Pilot](examples/math-results-pilot/README.md) | A real 50-problem Lean dataset, versioned candidates, measured lexical and embedding results, and a prefilled SQLite cache. |
| [Matching workflows](docs/matching-workflows.md) | Application-owned scoring and eligibility, multi-stage retrieval, fusion, API callbacks and cache configuration. |
| Document review | [Runnable workflow](src/aware/examples/document_review.py) with matching, branching, approval and evaluation. |
| Casting | [Prediction-backed matching](src/aware/examples/casting.py). |

## Testing, benchmarking and evaluation

AWARE distinguishes implementation tests, reference-based evaluation and resumable benchmark campaigns.

- Run `uv run pytest --cov` for code tests.
- Use `EvaluationCase`, evaluators and metrics for reference-based quality measurements.
- Use `BenchmarkRunner` to compare configurations, persist case results and resume interrupted campaigns.
- Use `compare_baseline`, `paired_comparison` and `validate_predeployment` to assess a candidate workflow.

The complete [testing, benchmarking and evaluation guide](docs/testing-and-evaluation.md) explains the APIs and their limits. The [Math Results Pilot report](examples/math-results-pilot/results/performance.json) records actual Recall@K measurements, local embedding model details, cache calls and timings.

## Development checks

~~~console
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest --cov
~~~

CI checks Python 3.11 through 3.15. The coverage threshold is 85%.

## Project documents

- [Architecture](docs/architecture.md)
- [Testing, benchmarking and evaluation](docs/testing-and-evaluation.md)
- [Matching workflows](docs/matching-workflows.md)
- [Contributing](CONTRIBUTING.md)
- [Security policy](SECURITY.md)
- [Changelog](CHANGELOG.md)

## Licence

AWARE's library code uses the [MIT licence](LICENSE). The Math Results Pilot includes third-party source material with component-specific terms. See [the dataset card](examples/math-results-pilot/data/README.md) and `sources.json` before redistributing corpus files. The library licence does not relicense the dataset.

# AWARE

[![CI](https://github.com/guibaure/aware/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/guibaure/aware/actions/workflows/ci.yml)
![Python 3.11–3.15](https://img.shields.io/badge/python-3.11%E2%80%933.15-blue)
[![MIT licence](https://img.shields.io/badge/licence-MIT-green.svg)](LICENSE)

AWARE (Agentic Workflow Automation, Recovery & Evaluation) is a Python library for
**hierarchical multiagentic workflows**.

A parent agent assigns tasks to child agents and reviews their results. Children
inherit their parent's constraints and can delegate further, up to a depth you set.

AWARE saves progress in SQLite so you can resume interrupted runs without repeating
completed work. The library has no runtime dependencies. The API is in alpha.

## Quick start

The [theorem team](examples/theorem_agent/durable.py) predicts which mathematical
results a proof cites.

```text
Parent agent     Decides which suggestions to keep
├── Researcher   Searches a collection of Lean declarations
├── Ranker       Selects and ranks ten candidates
└── Critic       Checks candidate IDs and quoted passages
```

From the repository root, run these commands in a Python 3.11+ virtual environment.
The example uses a simulated model and needs no API key.

```sh
python -m pip install .
python -m examples.theorem_agent.run team --offline --limit 1 --state-dir .aware
python -m examples.theorem_agent.evaluate --state-dir .aware
```

The first run prints `10 suggestions`. Repeat the team command to reuse the results
saved in `.aware/`.

The evaluator reports `"acceptance": "satisfied"` when the team's checks pass.
Precision and recall measure how well the suggestions match the proof's citations.

## Build your own team

1. **Define each role** with `DelegationSpec`. Give each child an objective, context,
   allowed operations and a budget for model calls.
2. **Run the children** sequentially or in parallel with `schedule`. Each result
   includes a verdict on whether the child met its objective.
3. **Record the parent's decision** with `settle`. Specify which proposals the
   parent accepts or disputes and why.

See the [Python delegation example](docs/durable-execution.md#delegate-to-several-agents).

## Guides and examples

- [Run and resume single-agent or team workflows](docs/durable-execution.md)
- [Require human approval for tool calls](docs/architecture.md#running-a-step)
- [Connect a model to the theorem agent](examples/theorem_agent/README.md#plug-a-model-in)
- [Match records](docs/matching-quickstart.md) and [combine search methods](docs/matching-workflows.md)
- [Evaluate workflows and compare benchmarks](docs/testing-and-evaluation.md)
- [Explore the architecture](docs/architecture.md) or [browse all examples](examples/README.md)

## Help and contributions

[Open an issue](https://github.com/guibaure/aware/issues) for bugs or feature
requests. [Report vulnerabilities privately](SECURITY.md).

[Contributing](CONTRIBUTING.md) · [Code of conduct](CODE_OF_CONDUCT.md) · [Changelog](CHANGELOG.md)

## Licence

The [MIT licence](LICENSE) covers the AWARE library. The
[Math Results Pilot](examples/math_results_pilot/README.md) dataset has
[separate licence terms](examples/math_results_pilot/data/README.md#licensing).

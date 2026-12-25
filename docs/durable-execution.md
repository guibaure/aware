# Durable execution

The experimental operation journal stores JSON in SQLite. An application supplies
the data, versioned components, approval rules and output validators. A worker
only needs the registered component and its own provider configuration.

## Run the offline example

From a checkout with Python 3.11 or newer and uv installed, run

```sh
uv sync --locked --extra service
uv run python -m examples.theorem_agent.run agent --offline --limit 1 --review off --execution distributed-local --state-dir /tmp/aware-theorem-demo
uv run python -m examples.theorem_agent.run team --offline --limit 1 --review off --execution distributed-local --state-dir /tmp/aware-theorem-team
uv run python -m examples.theorem_agent.evaluate --state-dir /tmp/aware-theorem-team
```

Repeat a command with the same options to reconstruct its JSONL export from the
journal. Use `--repetition 2` for another trial. Each trial has a separate run ID.
Keep the state directory private. It contains prompts, model replies and outputs.
The examples use a lexical search over the bundled data and a simulated chat
model. Their scores test the evaluation path and say nothing about LLM quality.
Semantic replay requires the actual embedding cache and its verified digest.

The single agent searches and submits. In the team, a lexical researcher returns
candidates and sources, a ranker proposes an order and a deterministic critic
flags failed checks. The resolution keeps disputed items visible. Evaluation
scores the proposed ranking. Neither the critic nor the arbiter records a human
decision. Use `--supervisor audit` to check the resolution and `--arbiter model
--arbitration 1` for one advisory round on disputes. Use `--ranker-model` and
`--arbiter-model` to select models on the same endpoint.

## Add an application

```python
from pathlib import Path
from aware import ExecutionManifest, Journal, OperationResult
from aware.config import resolve

settings, origins = resolve({})
manifest = ExecutionManifest("catalogue-v1", settings, origins)
run = Journal(Path(".aware/example.db")).open("request-42", manifest)


def lookup(op):
    return OperationResult({"matches": sorted(op.inputs["ids"])}, {})


matches = run.perform("lookup/0", {"ids": ["b", "a"]}, lookup, lambda reply: reply["matches"])
assert matches == ["a", "b"]
```

Give each loop occurrence a stable location. Change the manifest version when
changing a validator, tool or data dependency. Opening a session fences older
writers. A physical attempt records intent before calling the executor, then
the raw reply and usage, then the validated output. A failed validation resumes
from the reply. A missing reply pauses by default. Use `Session.reconcile` with
a verified receipt or explicitly authorize another bounded attempt with
`--retry-uncertain`. A provider may bill both calls.

Pass `session=run` to `WorkflowRunner` to journal tool and driver calls alongside
its ordinary run store. The session key must match the run ID. Set
`model_driver=True` or `model_tools=("rank",)` to count one physical model
call per invocation. Use separate operations for components making multiple
requests. The session's step limit counts driver decisions as well as tools.
The two stores have separate transactions. A saved operation can be replayed
if the outer run store failed before recording the transition.

Use `aware.prompts.generate_prompt` to persist a generated definition. Its executor
must return the definition as a JSON object. The renderer checks roles, fragments
and variable types. Applications validate the meaning of the output.

Use `aware.agents.delegate` with ordered specs and a distinct group per loop.
Open each child with `child_session`, publish with `finish` and poll with `join`.
An incomplete join returns None. The application schedules the children.
The grant reserves physical model calls. Unused calls return at completion,
including accounting for descendants. Cancellation fences writers and preserves
outstanding reservations. It cannot retract a request already sent.

For matching, `aware.matching.execution.compile_matching_workflow` accepts a
workflow, a mapping with `catalogue` and `catalogue_revision`, and a manifest.
Use the returned definition, tools and codec together. The recovery boundary
is currently a batch. For filters, `require_representation` rejects missing or
null data and accepts an empty extraction. Supply a decision for every input ID
in order and explicitly choose retain, exclude or pause for uncertainty.

## Transport and isolation

Embedded calls run in process. Distributed-local starts a loopback coordinator
and spawned chat workers. The service extra currently uses the standard library.
Configuration resolves command line, environment, .env and defaults in order.
The effective configuration and its origins contribute to pilot run identity.

In remote mode the pilot hosts the coordinator. Configure AWARE_BIND, AWARE_PORT,
AWARE_CERT and AWARE_KEY on that host. Supply a random AWARE_WORKER_TOKEN of at
least 32 printable ASCII characters on both hosts. Provision a matching trusted
chat model on the worker, then call `aware.remote.serve_worker(host, port, model)`.
Use a certificate trusted by that worker. Only use simulated workers for offline
runs. Remote workers must be trusted with all assigned inputs. They receive
JSON and select a preinstalled chat component. The pilot cannot attest which
provider an independently provisioned worker actually uses.

The optional Linux `aware.sandbox.Sandbox` requires runsc and a dedicated
operator-provisioned root filesystem with an executable /tool for UID 65534.
It accepts JSON on stdin and returns up to 1 MiB of JSON. Never use a host
filesystem as the image. Verify cgroup enforcement on the deployment host.

## Verification and limits

```sh
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest -q --cov
uv build
uv run --isolated --no-project --with dist/*.whl python -I -c "import aware"
```

| Area | Tested behavior | Remaining work |
| --- | --- | --- |
| Operations | Restart, stale writer, raw replay, explicit retry, reconciliation | Full crash matrix, linked reruns and audited policy changes |
| Workers | Spawned processes, parallel replies, TLS loopback | Durable request deduplication, client control API, heartbeats and artifact endpoints |
| Composition | Child grants, ordered joins, cancellation and nested accounting | Automatic scheduling and atomic coordination with the outer run store |
| Matching | Typed result round trip and explicit filter decisions | Independent preparation, retrieval, fusion and reranking checkpoints |
| Evaluation | Offline scoring from saved pilot outputs | Shared durable evaluation lifecycle across benchmark applications |
| Isolation | Optional runsc test with static GCC fixture | Full deployment resource and hostile workload matrix |

See [testing and evaluation](testing-and-evaluation.md) for benchmark conventions.

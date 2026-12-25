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

A run that stops prints its identifier and the reason. The same command continues it from
the saved work. Three situations need a decision first:

- **A call was lost, or its reply is invalid.** Add `--retry-uncertain` to allow another
  bounded attempt. A provider may bill both.
- **A limit is used up.** Raise it with the command below, then repeat the original one.
  The history of the run keeps the reason and the previous settings.
- **A role failed for good.** Start another trial with `--repetition`.

```sh
uv run python -m aware.control /tmp/aware-theorem-demo/operations.sqlite3 RUN_ID --max-model-calls 60 --reason "Longer proof"
```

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
writers. A physical attempt records its intent before calling the executor, then
the raw reply and usage, then the validated output.

What happens on resume depends on what was saved:

| Saved | On resume |
| --- | --- |
| Validated output | It is returned. Nothing runs. |
| Raw reply | It is validated again. If it is still invalid, only `retry=True` replaces it. |
| Intent only | The run pauses. `Session.reconcile` accepts a verified reply, and `retry=True` or the `retry` policy allows another attempt. |
| Deferred by the executor | `OperationPendingError` until the reply arrives. The `retry` policy doesn't repeat it. |

`Session.configure` raises a limit or changes a policy, with a reason. Unfinished
children inherit the change, except for their call budget. The original manifest
still opens the run.

Pass `session=run` to `WorkflowRunner` to journal tool and driver calls alongside
its ordinary run store. The session key must match the run ID. Set
`model_driver=True` or `model_tools=("rank",)` to count one physical model
call per invocation. Use separate operations for components making multiple
requests. The session's step limit counts driver decisions as well as tools.
Without a `store`, the runner keeps its checkpoints in the journal, and commits
each transition with the output of its operation. With a separate store, a saved
operation is replayed if that store failed before recording the transition.

Use `aware.prompts.generate_prompt` to persist a generated definition. Its executor
must return the definition as a JSON object. The renderer checks roles, fragments
and variable types. Applications validate the meaning of the output.

### Delegate to several agents

`schedule` runs a group of children, in parallel up to the `parallelism` setting,
and returns their results in declaration order. Each child has its own context,
capabilities and call budget. After an interruption, the same call runs only the
unfinished children. Use a distinct group name for each loop occurrence.

```python
from aware import BudgetGrant, ChildFailedError, DelegationSpec, ResolutionResult, schedule, settle


def work(child):
    if not child.settings["context"]:
        raise ChildFailedError("Nothing to read")
    return len(child.settings["context"])


def keep_completed(joined):
    kept = tuple(c.run_id for c in joined.children if c.status == "completed")
    disputed = tuple(
        {"run_id": c.run_id, "evidence": c.diagnostic}
        for c in joined.children
        if c.status != "completed"
    )
    return ResolutionResult(kept, disputed, "Keep what the readers could read.")


specs = tuple(DelegationSpec("reader-v1", text, ("local",), BudgetGrant(0)) for text in ("abc", ""))
joined = schedule(run, "readers/0", specs, work)
decision = settle(run, "decision/0", joined, keep_completed)
assert [child.status for child in joined.children] == ["completed", "failed"]
assert len(decision.disputed) == 1
```

A child's operations can use only the capabilities granted to it: "model" for calls
that count against the budget, "local" for the others. To check outputs, name an
`output_contract` in each specification and pass the validators to `schedule` or
`finish`, such as `contracts={"summary-v1": check_summary}`. A validator returns the
output to publish, or raises and leaves the child open. An unregistered name stops the
group before any child runs.

A `ChildFailedError` closes its child with a diagnostic. Any other exception
interrupts the group. `settle` saves one resolution, which must retain or dispute
every proposal. For an arbiter, delegate its opinion first, then read it in the
resolver. A resolver that returns None waits for the application, which passes its
decision to `Session.reconcile`.

A grant reserves physical model calls. Unused calls return when the child completes
or fails, and lost calls stay charged. Cancellation fences writers and keeps the
reservation. It can't retract a request already sent. A parent that joins a
cancelled child receives a `cancelled` result.

In a `WorkflowRunner`, the `Delegate` and `Join` tools release the worker while the
children run. The run waits as `waiting_children`. An operation that its executor
deferred leaves the run as `waiting_operation`.

### Match and filter records

`aware.matching.execution.compile_matching_workflow` accepts a workflow, a mapping
with `catalogue` and `catalogue_revision`, and a manifest. Use the returned
definition, tools and codec together. Catalogue and batch preparation, each query,
and each retrieval, fusion, filter and reranking stage have their own checkpoint.
An opaque component is one checkpoint. List it in `model_stages` if it makes one
billable call per invocation.

With the same model replies, a resumed run gives the same results as a direct one,
including rejections, abstentions and errors. The semantic stage saves the list of
texts to embed, so that a cache filled in the meantime doesn't change its requests. If
that cache lost vectors that the run relies on, the run stops until they are restored.
The cache must always hold the same vector for a text: change `revision` or `space` with
the model. A transport error, such as a refused connection or a response that isn't a JSON
object, fails the query in a direct run and pauses a durable one.

For filters, `require_representation` rejects missing or null data and accepts an
empty extraction. Supply a decision for every input ID in order, and choose retain,
exclude or pause for uncertainty. `CandidateBatch.decisions` keeps the log of every
filter, including the decisions about excluded candidates. In a durable run, `pause`
stops the runner before the ranking is saved. Record the decision, then resume with
`resolution="retry"`. In a direct run, the query fails with `DecisionRequiredError`.

## Transport and isolation

Embedded calls run in process. Distributed-local starts a loopback coordinator
and spawned chat workers. The service extra currently uses the standard library.
Configuration resolves command line, environment, .env and defaults in order.
The effective configuration and its origins contribute to pilot run identity.

A coordinator can also serve registered workflows to clients. Pass `workflows`, a
`client_token` and a `journal` to `aware.service.coordinator`, then send commands with
`aware.remote.command`. Each mutation carries a request ID, and the revision it
expects if the run exists. A repeated request returns its first response.

| Command | Effect |
| --- | --- |
| `/start` | Start a registered workflow |
| `/status` | Return the status, the reason for a pause, the output and pending operations |
| `/resume`, `/retry` | Continue, with or without permission to repeat a lost call |
| `/reconcile` | Accept a saved receipt, or a `raw` reply with its `evidence`. Set `operation_run` for a child |
| `/configure`, `/cancel` | Change a policy with a reason, or cancel the tree |
| `/artifacts/put`, `/artifacts/read` | Store or read verified bytes of the run |

A worker registers its components by versioned name. A workflow calls one with
`execute.using("name-v1")`. A missed heartbeat marks an operation as suspect, but
never repeats it. An idle worker asks for work again every 30 seconds. If the coordinator
is unreachable, a worker keeps trying for about 30 seconds, so a quick restart loses
neither the worker nor a finished reply. A worker that the coordinator started itself takes
no more work once that process has died. A worker whose assignment was lost on the way
receives it again only if the run still waits for it.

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
filesystem as the image. The profile limits memory, processes and CPU through
cgroups. If the host can't enforce them, runsc refuses to start the tool.

## Verification and limits

```sh
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest -q --cov
uv build
uv run --isolated --no-project --with dist/*.whl python -I -c "import aware"
```

| Area | Tested behaviour | Limits |
| --- | --- | --- |
| Operations | A stop after every commit of the single agent and of the team, a stale writer, lost, late and invalid replies, raised limits | No exactly-once execution if the provider doesn't deduplicate requests |
| Reruns | A new run linked to a finished one, which can take over its artifacts with `Artifacts.adopt` | The artifacts of its children aren't covered |
| Workers | Separate processes, TLS on loopback, repeated requests, a disconnected client, a coordinator killed during a call, idle workers, a call cancelled, replaced or timed out before a worker receives it | One coordinator, without failover. Workers must be restarted after a long outage |
| Agents | Ordered joins, failures, cancellation, output contracts, capabilities, resolutions, nested budgets | The grant of an existing child can't grow |
| Matching | A stop after every commit, with the same results as a direct run for each outcome, and complete filter logs | Each run prepares its own catalogue |
| Evaluation | A new score from saved outputs, separate repetitions | The scores of simulated models say nothing about LLM quality |
| Isolation | Network, host files, secrets, endless output, CPU, memory and process limits, with runsc run as root | CI skips this test, because its runners don't have runsc |

See [testing and evaluation](testing-and-evaluation.md) for benchmark conventions.

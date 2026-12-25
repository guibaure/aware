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
- **An objection needs a ruling**, with `--dispute wait`. See [below](#settle-an-objection).

```sh
uv run python -m aware.control /tmp/aware-theorem-demo/operations.sqlite3 RUN_ID --max-model-calls 60 --reason "Longer proof"
```

The single agent searches and submits. In the team, a lexical researcher returns
candidates and sources, a ranker proposes an order and a deterministic critic
flags failed checks. `--critic-model` asks a model for objections as well. The
resolution keeps disputed items visible. Evaluation scores the proposed ranking.
Neither the critic nor the arbiter records a human decision. Use `--supervisor audit`
to check the resolution and `--arbiter model --arbitration 1` for one advisory round
on objections. Use `--ranker-model` and `--arbiter-model` to select models on the same
endpoint.

### Settle an objection

A fixed policy qualifies each suggestion and leaves the suggestion itself unchanged:

| Status | When |
| --- | --- |
| `accepted` | It names an authorised candidate, both quotes are found, and no objection is open. |
| `refused` | One of these checks fails, or a person upheld an objection. |
| `disputed` | A critic's objection is open. |

Only a person can close an objection. An arbiter's advice is saved and closes nothing, however
many agree. The run asks for no advice that its budget can't pay for, and none while the outcome
of another call is unknown. `--dispute` then decides:

- `partial`, the default, delivers every suggestion with its status. The verdict is then
  `indeterminate`, or `not_satisfied` if a check also failed.
- `wait` stops the run, and prints each objection with its identifier. Rule on it, then repeat
  the original command:

```sh
uv run python -m examples.theorem_agent.rule STATE_DIR RUN_ID OBJECTION dismissed --reason "The hypothesis is there"
```

Coming from another version of the library is a diagnostic: it is reported and refuses nothing.
A run without suggestions is an abstention, and its verdict is `indeterminate`. Without a model
critic nobody raises objections, so `satisfied` then only covers the candidates and the quotes.

Each exported row holds the objective, the observations, the decisions, the status of each
suggestion and the verdict. `evaluate --state-dir` judges the saved rows again with the current
rules, without calling a model.

A different model, prompt or policy is a different run. To link it to the one that it replaces,
add the name of that series and a reason. Both then share one budget:

```sh
uv run python -m examples.theorem_agent.run team --offline --limit 1 --dispute wait --state-dir STATE_DIR --after team-0123456789abcdef --reason "Wait for a ruling"
```

## Add an application

```python
from pathlib import Path
from aware import ExecutionManifest, Journal, ObjectiveSpec, OperationResult
from aware.config import resolve

rules = {
    "found-v1": lambda output, observations: bool(output),
    "answered-v1": lambda output, observations: output is not None,
    "clarify-first-v1": lambda context, action: action.reserves is not None,
}
objective = ObjectiveSpec(
    "find-records-v1", {"found": "found-v1"}, preferences=("clarify-first-v1",)
)
settings, origins = resolve({})
manifest = ExecutionManifest("catalogue-v1", settings, origins, objective)
journal = Journal(Path(".aware/example.db"), rules)
run = journal.open("request-42", manifest)


def lookup(op):
    return OperationResult({"matches": sorted(op.inputs["ids"])}, {})


matches = run.perform("lookup/0", {"ids": ["b", "a"]}, lookup, lambda reply: reply["matches"])
assert matches == ["a", "b"]
```

The journal refuses a run whose objective names a rule that it doesn't have.
`Session.complete` seals the run and returns its [verdict](architecture.md#objective-and-acceptance).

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

`Session.configure` raises a limit, or changes the approval or retry policy, with a
reason. Unfinished children inherit the change, except for their call budget. The original
manifest still opens the run. Any other change needs a [linked run](#replace-a-run).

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
and variable types. It doesn't check that `schema` is a valid JSON Schema. To refuse a
definition before it is published, pass a `check` that raises, such as a full validator.

If a run stops as `uncertain` and you know that the effect took place, resume it with
`resolution="completed"` and the resulting state. The journal then records the outcome too. A
step that saves its own operations needs `Session.reconcile` for each of them, then a retry.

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


reading = ObjectiveSpec("read-v1", {"answered": "answered-v1"})
specs = tuple(
    DelegationSpec("reader-v1", text, ("local",), BudgetGrant(0), reading) for text in ("abc", "")
)
joined = schedule(run, "readers/0", specs, work)
decision = settle(run, "decision/0", joined, keep_completed)
assert [child.status for child in joined.children] == ["completed", "failed"]
assert len(decision.disputed) == 1
assert joined.children[0].acceptance.verdict == "satisfied"
```

When the children have different roles, pass `schedule` one function per target, such as
`{"reader-v1": work, "critic-v1": check}`. It refuses an unknown target before it reserves
anything.

Each child has its own objective, and inherits the constraints of its parent. It also inherits
the deadline and the [execution settings](../src/aware/config.py), but no other setting: pass
the rest in `inputs`. Its result carries a status, a verdict and the identities of its
observations, which the parent can read once the child is closed.

A child's operations can use only the capabilities granted to it: "model" for calls
that count against the budget, "local" for the others. To check outputs, name an
`output_contract` in each specification and pass the validators to `schedule` or
`finish`, such as `contracts={"summary-v1": check_summary}`. A validator returns the
output to publish, or raises and leaves the child open. An unregistered name stops the
group before any child runs.

A `ChildFailedError` closes its child with a diagnostic. Any other exception
interrupts the group. `settle` saves one resolution, which must retain every proposal, or
dispute it with evidence. For an arbiter, delegate its opinion first, then read it in the
resolver. A resolver that returns None waits for the application, which passes its
decision to `Session.reconcile`.

A grant reserves physical model calls. Unused calls return when the child completes
or fails, and lost calls stay charged. Cancellation fences writers, and returns only the
calls that were never sent. It can't retract a request already sent. A parent that joins a
cancelled child receives a `cancelled` result.

In a `WorkflowRunner`, the `Delegate` and `Join` tools release the worker while the
children run. The run waits as `waiting_children`. An operation that its executor
deferred leaves the run as `waiting_operation`.

### Decide from evidence

`Session.observe` saves a result with its type, its subject, its source and its limits. The
source is a completed operation of the run, or a closed child. `Session.record` saves an
answer that the application already holds, such as a person's, as a completed operation. An
observation proves neither its truth nor the right to read it: a run reads its own and those
of its closed direct children.

`decide` chooses the next action of a run. A policy proposes actions from a `DecisionContext`:
the objective, the observations, the capabilities, the deadline, the calls used, reserved and
left, and the calls whose outcome is unknown.

```python
from aware import Action, Intent, decide

report = run.observe("matches-v1", "request-42", matches, source="lookup/0")


def next_action(context):
    seen = tuple(item.identity for item in context.observations)
    return (
        Action("stop", "The matches are enough", seen),
        Action("explain", "Say why they match", seen, Intent("explain", matches, model=True)),
    )


choice = decide(run, "next/0", "clarify-v1", next_action)
assert (choice.action, choice.reserved) == ("explain", ("explain",))
run.perform(
    "explain", matches, lambda op: OperationResult("They match.", {}), str.strip, model=True
)
assert run.complete(matches).verdict == "satisfied"
```

1. An action is refused if its evidence isn't available to the run, if it needs a capability, a
   step or a call that the run doesn't have, if the deadline has passed, or if a constraint of the
   objective doesn't return True.
2. The preferences rank the others, in order. They never compensate for a refusal.
3. The decision, its reservation and the operation or children that it starts are saved in one
   transaction. The caller then runs the work, with the same arguments.

If the context changed in the meantime, nothing is saved and the policy receives the new one. To
let a model propose, call `Session.perform` first and read its saved reply in the policy: it isn't
asked again. Waiting, abstaining and stopping are actions too. A decision with `wait=True` is made
again once its context has changed. `decision_history` returns every decision with its context.

The constraints are checked again just before the reserved work starts. If one now refuses it,
because of a new observation for example, nothing is sent and `StaleDecisionError` is raised. Call
`decide` again with the same location: it withdraws that work and saves a new decision. A new
group of children then needs another name. A withdrawn operation can't start until another
decision reserves it.

Add `deadline`, in seconds since the epoch, to the settings of the manifest. After it, no decision
can start work and no model call can be sent, but the run can still save a decision to stop and
complete with what it has. A call that was already sent isn't interrupted.

### Replace a run

A change of objective, prompt or decision policy needs a new run, linked to the first one:

```python
better = ExecutionManifest("catalogue-v2", settings, origins, objective)
linked = journal.fork("request-42", "request-42-v2", better, reason="Better prompt")
assert linked.replaces() == ("request-42", "Better prompt")
assert linked.context().used == 1
```

`Journal.fork` cancels the first run if it could still progress. That run keeps its manifest,
observations and decisions, and none of its operations starts again. Linked runs share one budget,
so the limit of the new run also covers the calls already sent, including the uncertain ones.
`Session.usage` still counts each call in one run only.

The new run starts without results. `Session.adopt` reuses an observation of the first run, and
`Artifacts.adopt` an artifact, if you state what it depends on, such as
`depends=("definition", "model")`. They refuse it if a dependency has changed, or if you state none
and the runs differ. For a run that a client started, "input" names its input. The artifacts of
the children of the first run can be adopted in the same way.

`Session.rerun` is different: it repeats a completed run with the same manifest and a budget of its
own. Independent repetitions must stay independent, so it can't adopt observations, nor an artifact
that the reply of a model refers to. It can adopt the other artifacts, such as inputs.

### Match and filter records

`aware.matching.execution.compile_matching_workflow` accepts a workflow, a mapping
with `catalogue` and `catalogue_revision`, and a manifest. Use the returned
definition, tools and codec together. Catalogue and batch preparation, each query,
and each retrieval, fusion, filter and reranking stage have their own checkpoint.
An opaque component is one checkpoint. List it in `model_stages` if it makes one
billable call per invocation.

A prepared catalogue or batch is saved once in the journal. Every query and run with the same
workflow, records and exclusions reuses it. A preparation that asks a model, or whose catalogue
isn't JSON, stays in its own run.

With the same model replies, a resumed run gives the same results as a direct one,
including rejections, abstentions and errors. The semantic stage saves the list of
texts to embed, so that a cache filled in the meantime doesn't change its requests. If
that cache lost vectors that the run relies on, the run stops until they are restored.
The cache must always hold the same vector for a text: change `revision` or `space` with
the model. A transport error, such as a refused connection or a response that isn't a JSON
object, fails the query in a direct run and pauses a durable one.

For filters, `require_representation` rejects missing or null data and accepts an
empty extraction. Supply a decision for every input ID in order, and choose retain,
exclude or pause for uncertainty. An exclusion must cite its `evidence`. Without any, answer
"indeterminate". `CandidateBatch.decisions` keeps the log of every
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
`aware.remote.command`. Each value is a `Workflow` with an objective and a function, and the
coordinator doesn't start if its journal lacks one of their rules. Each mutation carries a
request ID, and the revision it expects if the run exists. A repeated request returns its first
response.

| Command | Effect |
| --- | --- |
| `/start` | Start a registered workflow. With `replaces`, `reason` and the `revision` of that run, link it to the run that it replaces |
| `/status` | Return the status, the reason for a pause, the output, the verdict and pending operations |
| `/resume`, `/retry` | Continue, with or without permission to repeat a lost call |
| `/reconcile` | Accept a saved receipt, or a `raw` reply with its `evidence`. Set `operation_run` for a child |
| `/configure`, `/cancel` | Change a policy with a reason, or cancel the tree |
| `/artifacts/put`, `/artifacts/read` | Store or read verified bytes of the run |

A worker registers its components by versioned name. A workflow calls one with
`execute.using("name-v1")`. To exchange files with the coordinator, register
`aware.worker.WithArtifacts(component)`. The component also receives `artifacts`, whose `read`
and `put` reach the artifacts of its run until it replies. A request can hold 8 MiB, so an
artifact about 6 MB. A missed heartbeat marks an operation as suspect, but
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
| Decisions | Stale contexts, forbidden evidence, concurrent decisions, a constraint broken before the work starts, a stop between a decision and its call, and the budget of the reserved call | Rules are application code: they run inside the transaction and must be quick and free of side effects |
| Linked runs | Origin and reason, one budget across several links, uncertain calls, reuse by stated dependency | The engine compares the stated dependencies. It can't tell whether one is missing |
| Reruns | A repetition of a completed run, which can take over its artifacts and those of its children | An artifact is recognised as a model's reply by its digest in that reply. A copy that a later step makes isn't |
| Workers | Separate processes, TLS on loopback, artifacts, repeated requests, a disconnected client, a coordinator killed during a call, idle workers, a call cancelled, replaced or timed out before a worker receives it | One coordinator, without failover. Workers must be restarted after a long outage |
| Agents | Ordered joins, failures, cancellation, output contracts, capabilities, resolutions, nested budgets | The grant of an existing child can't grow |
| Matching | A stop after every commit, with the same results as a direct run for each outcome, and complete filter logs | Shared preparations stay in the journal until you delete it |
| Evaluation | A new score from saved outputs, separate repetitions | The scores of simulated models say nothing about LLM quality |
| Isolation | Network, host files, secrets, endless output, CPU, memory and process limits, with runsc run as root | CI skips this test, because its runners don't have runsc |

See [testing and evaluation](testing-and-evaluation.md) for benchmark conventions.

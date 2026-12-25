# Architecture

AWARE has four parts that share one rule: **state that matters is written to a store
before anything depends on it**. Workflows checkpoint every transition, benchmarks reserve
every case before running it, and matching pipelines report every stage instead of hiding
failures.

## Modules

| Module | Responsibility |
|---|---|
| `aware.objectives` | `ObjectiveSpec`, `Observation`, `DecisionContext`, `DecisionRecord`, and the acceptance verdict. |
| `aware.contracts` | Workflow vocabulary: `Step`, `Branch`, `Subworkflow`, `WorkflowDefinition`, `WorkflowTool`, `AgentDriver`, `RunResult`. |
| `aware.policies` | `ActionPolicy`: `AUTOMATIC`, `APPROVAL`, `FORBIDDEN`. |
| `aware.composition` | Compiles a definition and its subworkflows into one graph of qualified step names. |
| `aware.runtime` | `WorkflowRunner`: runs the graph, applies policies, resumes runs. |
| `aware.storage` | Codec and store protocols, plus the SQLite implementations. |
| `aware.execution` | `Journal` and `Session`: operations, attempts, receipts, budgets and audited changes. |
| `aware.config` | Settings from the command line, the environment, `.env` and defaults, with their origin. |
| `aware.prompts` | Versioned prompt definitions, rendering and generated prompts. |
| `aware.agents` | Delegations, joins, resolutions and call budgets. |
| `aware.decisions` | Admissible actions, preferences, and decisions saved with what they reserve. |
| `aware.artifacts` | Verified bytes, stored before their reference is published. |
| `aware.service`, `aware.control` | Coordinator: worker assignments, client commands and the `python -m aware.control` command. |
| `aware.worker`, `aware.remote` | Worker loop and TLS clients. |
| `aware.sandbox` | Optional gVisor executor for untrusted tools. |
| `aware.evaluation` | Cases, results, metrics and paired comparisons. |
| `aware.benchmark` | `BenchmarkRunner`, baseline comparison, pre-deployment validation. |
| `aware.matching` | Exports the main names of the next five modules. Import the other four directly. |
| `aware.matching.contracts` | Values that the stages exchange, and the protocols of the components. |
| `aware.matching.engine` | `Pipeline` and `ComponentRegistry`. |
| `aware.matching.preparation` | `BuilderPreparation`: builds the representations that components require. |
| `aware.matching.retrieval` | `RefinedRetriever` and `FusionRetriever`. |
| `aware.matching.workflow` | `MatchingWorkflow` and its stages: scoring, fusion and reranking. |
| `aware.matching.eligibility` | `run_excluding`: hides records from a query before preparation. |
| `aware.matching.lexical` | `lexical_pipeline`: term overlap and IDF cosine. |
| `aware.matching.catalogue` | `SQLiteCatalogue`: records and cached vectors. |
| `aware.matching.model_api` | Optional client for embedding and chat endpoints, and the hybrid search built on it. |

## Workflows

### Definition and compilation

A `WorkflowDefinition` is a start step plus named steps. A step is one of:

- `Step(name, tool, next_step)`: call a tool, then go to `next_step` (or end).
- `Branch(name, choose, targets)`: `choose(state)` returns one declared target, or `None` to
  leave the enclosing workflow.
- `Subworkflow(name, definition, next_step)`: run another definition, then continue.

The definition validates itself on construction: unique step names, a valid start and
valid transitions. `compile_workflow` then expands subworkflows into one graph whose names
are qualified by their parent (`review/publish`), so a definition can be reused. It rejects
recursive inclusion, name collisions and tools missing from the runner.

Instead of a definition, a runner can take an `AgentDriver`, whose `choose(state, tools)`
names the next tool or returns `None` to stop.

### Objective and acceptance

Every definition, subworkflow and driver declares an `ObjectiveSpec`: at least one mandatory
criterion, each with the versioned name of its evaluator. The application passes the evaluators
as `rules`, and the runner refuses an objective that names an unknown one before it runs
anything. An evaluator receives the final state and the observations of the run. It returns
True, False, or None if it can't tell.

`RunResult.acceptance` is separate from `RunResult.status`. A run can complete without
achieving its objective.

| Verdict | Meaning |
|---|---|
| `satisfied` | Every mandatory criterion is satisfied. |
| `not_satisfied` | At least one mandatory criterion isn't. |
| `indeterminate` | None is known to fail, but at least one isn't established. An unfinished run starts here. |

Diagnostics are criteria that inform and never block. If an evaluator raises, its criterion stays
indeterminate and `errors` says why: the output is saved, so `assess` can judge it again.
`RunResult.nested` holds the verdict on each subworkflow. It is judged on the final state, and
stays `indeterminate` if the run skipped it. The steps of a subworkflow inherit its objective and
the constraints of the enclosing one.

[Durable execution](durable-execution.md#decide-from-evidence) adds observations, decisions and
linked runs.

### Running a step

For each step the runner:

1. stops with `limit_reached` if `max_steps` is exhausted (branches count as steps, and
   subworkflows share the budget);
2. resolves the policy: the configured one, otherwise `FORBIDDEN` for a tool with
   `external_effect=True` and `AUTOMATIC` for any other. The configuration can be a function
   of the state, for example to ask for approval above an amount. If it raises an error, the
   tool does not run;
3. stops with `forbidden`, or with `awaiting_approval` if approval has not been given;
4. derives the idempotency key `sha256(run_id:step_count:tool)` and calls the tool;
5. checkpoints the new state, step count and next step together with an event.

Tools are synchronous functions. Wrap an asynchronous one with `asyncio.run`, and start the
runner with `asyncio.to_thread` from an asynchronous application.

### Run lifecycle

```mermaid
stateDiagram-v2
    [*] --> ready: start
    ready --> completed: last step done
    ready --> awaiting_approval: policy is APPROVAL
    ready --> forbidden: policy is FORBIDDEN
    ready --> uncertain: external effect starts or fails
    ready --> failed: tool, selector or driver error
    ready --> limit_reached: step budget used
    uncertain --> ready: effect returns normally
    awaiting_approval --> ready: resume(approve=True)
    awaiting_approval --> rejected: resume(approve=False)
    uncertain --> ready: resume(resolution="retry" or "completed")
    failed --> ready: resume(resolution="retry")
    limit_reached --> ready: resume(resolution="retry")
    ready --> waiting_children: delegated work is unfinished
    ready --> waiting_operation: the executor deferred its reply
    waiting_children --> ready: resume()
    waiting_operation --> ready: resume()
```

`completed`, `rejected` and `forbidden` are final. A retry starts from the last checkpoint, so
it does not repeat the completed steps. Fix the cause first: a tool or a service that failed,
or a `max_steps` that was too low.

An approval can carry a new state: `resume(run_id, approve=True, edited_state=...)`. The
reviewer can then correct a draft, or supply an answer that the workflow waits for. The
policy applies again to the edited state.

### Recovery

`RunStore.save(row, event=...)` must commit the checkpoint and its event in one
transaction; the SQLite store does. The persisted row holds the encoded state, the step
count, the next step, the pending tool and the approval flag, so a new `WorkflowRunner`
built with the same definition resumes exactly where the previous one stopped.

An external effect is the one step that cannot be replayed blindly. The runner saves the
run as `uncertain` with an `effect_started` event **before** calling the tool, and only
returns it to `ready` after the tool returns and its result is persisted. A crash in
between leaves `uncertain` in the store. The caller then chooses:

- `resolution="completed"` with the resulting `completed_state`, if the effect is known to
  have happened;
- `resolution="retry"`, which runs the tool again with the **same** idempotency key, so a
  receiving system can deduplicate it.

These rules apply to a runner with its own store. With a `Session`, each tool call becomes a
durable operation, and `retry` reuses a saved reply instead of calling the tool again. See
[durable execution](durable-execution.md).

Events (`effect_started`, `approval_requested`, `approved`, `retry_authorized`,
`branch:<target>` and so on) are returned in `RunResult.trace`.

## Evaluation and benchmarks

An `EvaluationCase` has an identity, an input, an optional reference, and a flag saying
whether the reference is available. An `EvaluationResult` has a status (`completed`,
`abstained`, `rejected`, `empty` or `failed`), an optional prediction and probability, and
optional custom metrics. Missing references are counted, never scored as wrong, and an
undefined ratio is `None` rather than zero.

`binary_metrics` (counts, precision, recall, accuracy, Brier score) and `state_metrics`
(coverage and the mean of custom metrics) are ready-made aggregators; `BenchmarkRunner`
accepts any function with the same signature.

### Campaigns

`BenchmarkRunner.run(campaign_id, cases, configurations)`:

1. fingerprints the cases and each configuration with SHA-256 and registers the campaign;
   registering the same id with a different identity raises an error;
2. for every configuration and case, **reserves** the case in the store before running it;
3. runs `execute` then `evaluate` (an exception becomes a `failed` result) and records the
   result.

On a rerun, completed cases come from the store. A case that was reserved but never
recorded is `uncertain`, and the runner raises until `resolve_uncertain` supplies a verified
result or authorises a retry. Two processes cannot claim the same case.

### Comparison and validation

- `compare_baseline` returns metric differences for the configurations two reports share,
  and refuses reports whose dataset, case fingerprint, workflow or evaluator differ.
- `paired_comparison` aligns the results of two configurations case by case and passes
  them to a comparator: `binary_comparison` or `identifier_set_comparison`, or your own.
  It rejects result sets that do not cover each case exactly once.
- `validate_predeployment` checks explicit minimum and maximum metric bounds per
  configuration. An empty policy raises an error, and a missing or non-finite metric fails
  the check.

## Matching

[MatchingWorkflow](matching-workflows.md) composes arbitrary named retrieval stages and groups independent queries by eligible catalogue.

`Pipeline(spec, registry).run_batch(catalogue, queries)` runs:

1. `prepare_catalogue`, once per batch;
2. `prepare_batch`, once for all queries;
3. for each query: `prepare_query`, the retriever, the optional matcher, the optional
   reranker.

Components declare the representations they need as `ComponentRequirements` for the
`catalogue`, `batch_query` and `query` lifecycles. The pipeline merges them and asks the
preparation to confirm that it can build all of them when the pipeline is created.
`BuilderPreparation` does this from a list of `RepresentationBuilder`s.

Each query yields a `PipelineResult` with an outcome (`completed`, `empty_retrieval`,
`match_rejected`, `reranker_abstained` or `execution_failed`), the outcome of each stage,
timings, the candidates and a trace of `StageSnapshot`s. A component that raises, returns
the wrong type or invents a candidate produces `execution_failed` with `failure_stage` set.
A catalogue or batch failure fails every query of the batch. Invalid or duplicate query
identifiers raise before anything runs.

`RefinedRetriever` limits a generator's candidates and lets an assessor reorder them;
`FusionRetriever` merges several retrievers with a fusion function. Both raise a
`StageTraceError` that carries the snapshots collected so far.

## Testing and evaluation

Use the [testing, benchmarking and evaluation guide](testing-and-evaluation.md) for the test suite, evaluation semantics, resumable campaigns and comparison APIs.

## Extension points

| To change | Implement |
|---|---|
| Where runs are stored | `RunStore` |
| Where benchmark results are stored | `BenchmarkStore` |
| How state is serialised | `WorkflowCodec` (default `JsonCodec`) |
| How an agent picks tools | `AgentDriver` |
| Matching stages and storage | `MatchingWorkflow`, `MatchStage`, `SQLiteCatalogue` |
| Pipeline components | `Preparation`, `Retriever`, `Matcher`, `Reranker` |

## Constraints

- No runtime dependencies; the standard library only.
- Contracts are frozen dataclasses, and mappings in matching results are read-only.
- The package is typed (`py.typed`) and checked with `mypy --strict`.

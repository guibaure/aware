# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project aims to follow
[Semantic Versioning](https://semver.org/) once it leaves alpha.

## [Unreleased]

### Added

- Workflow definitions with steps, branches and reusable subworkflows, compiled into one
  graph with qualified step names.
- `WorkflowRunner` with an explicit `ActionPolicy` per tool, approval, a step limit and
  an agent-driver mode.
- Checkpoints and events saved in one transaction, in SQLite or in a custom `RunStore`.
- Recovery of runs that wait for approval, and of external effects that were interrupted
  (`uncertain`), with a stable idempotency key.
- Evaluation cases, results, binary and state metrics, and paired comparisons.
- Resumable benchmark campaigns with atomic case reservations, baseline comparison and
  pre-deployment validation.
- Matching pipelines with preparation, retrieval, matching and reranking, per-stage
  outcomes and traces, and refined and fusion retrievers.
- Examples: document review and casting.
- Typed package (`py.typed`), `mypy --strict`, Ruff, and a CI workflow for Python 3.11
  to 3.15.
- Ordered matching workflows with custom scoring, reciprocal-rank fusion, validated model
  reranking and eligibility filtering.
- Optional OpenAI-compatible embedding and reranking adapter with persistent SQLite
  catalogue and embedding cache.
- Math Results Pilot with the source dataset, lexical baseline metrics, locally generated
  embedding experiment and replayable cache.
- Testing, benchmarking and evaluation guide covering reference semantics, campaign
  recovery and baseline comparison.
- Docstrings for the whole public API.
- Action policies that depend on the state, given as a function.
- Approvals that carry an edited state, for corrections and for human input.
- Retry of a run that failed or used its step budget, from its last checkpoint.
- Lexical, semantic and hybrid search over records of any type, with functions that return
  the text of a query and of a record, and eligibility rules in `model_workflow`.
- `precision_at_k`, next to `recall_at_k`.
- `ModelAPI.chat`, which sends a conversation to a chat model. An error of the model server
  now carries the start of its message.
- Theorem agent example: an LLM agent on the maths pilot, with a model named in a `.env` file,
  a comparison of precision and recall, theorems held out from the tuning,
  a page to review its suggestions, and examples drawn
  from the reviews.
- Generic matching entry points for word search, stage composition and ranked IDs, with a
  record index helper that reports duplicate identifiers.
- Separate embedding and chat providers, a bounded reranking stage and reusable vector search.
- Shared ranking results, precision and recall aggregation, and retrieval ceilings.
- Matching quick-start guide for application records, model stages and evaluation.
- Durable operations: `Journal` and `Session` save the intent, raw reply and validated output of
  each call, so that a resumed run never repeats a confirmed one.
- Audited changes of limits and policies on a saved run, with `Session.configure` or
  `python -m aware.control`.
- Delegation to child agents with isolated contexts, call budgets, capabilities and output
  contracts, ordered joins, reported failures and saved resolutions, which can wait for an
  application decision.
- Versioned prompt definitions with fragments and typed variables, and generated prompts.
- A coordinator with authenticated workers and clients, on loopback or over TLS.
- Checkpoints between the stages of a matching workflow, and filters that keep a decision for
  every candidate.
- Evaluation of saved outputs without running the workflow again, and separate repetitions.
- Optional gVisor executor for untrusted tools.
- Theorem agent example: durable single-agent and team runs, offline or with workers.
- Objectives with mandatory criteria, checked before anything runs, and an acceptance verdict that
  is separate from the status of a run.
- Observations with their source and limits, and decisions saved with their context, their
  reservation and the work that they start.
- Linked runs, with `Journal.fork`, for a change of objective, prompt or policy. They share one
  budget, and reuse earlier results only if the stated dependencies haven't changed.
- `StaleDecisionError`: the constraints are checked again just before the work of a decision
  starts. `decide` then withdraws that work and decides again.
- `WithArtifacts` gives a component of a worker the artifacts of its run.
- `schedule` accepts one function per target, and `generate_prompt` a `check` that can refuse a
  generated definition.
- Durable matching saves each prepared catalogue once per journal.
- `BenchmarkRunner.reevaluate` keeps the failed executions, and the maths pilot saves its rankings
  before it scores them.
- Theorem agent example: a fixed policy that accepts, disputes or refuses each suggestion, rulings
  on objections, and verdicts recomputed from the exports.

### Changed

- `WorkflowDefinition`, `AgentDriver`, `ExecutionManifest` and `DelegationSpec` require an
  objective, and `WorkflowRunner` or `Journal` the rules that it names. The workflows of a
  coordinator are `aware.control.Workflow` values.
- A client that replaces a run sends its `revision`, and is refused if the run has progressed.
  `/status` returns the verdict `indeterminate` until the run completes.
- A child inherits only the deadline and the execution settings of its parent.
- A disputed proposal and an excluded candidate need evidence.
- `Artifacts.adopt` accepts the artifacts of the children of the replaced run. It refuses a rerun an
  artifact that the reply of a model refers to.
- Theorem agent example: every command uses the operation journal, in `results/` unless
  `--state-dir` names another folder. `runs.sqlite3` is no longer read. The identity of a run has
  changed too: a repeated command doesn't find the runs of an earlier version and calls the model
  again. Finish them with that version first.
- Cancelling a run returns the calls that its children never sent. It used to keep them reserved.
- Python 3.11 is the oldest supported version. Python 3.10 reached its end of life in
  October 2026.
- `str()` and `format()` of a public enum member return its value, such as `approval`.
- The model adapter is imported from `aware.matching.model_api`.
- The examples run from a clone of the repository, with `python -m examples.<name>`. The
  package no longer includes them.
- `ModelAPI.reranker` refuses a query or a record that is not text, unless `query_text` or
  `record_text` says what to send. It used to send the whole value.
- `model_workflow` refuses a query that is not text, unless `query_text` returns its text. It
  used to convert the query with `str`.
- `ModelAPI.semantic` calls the new `ModelAPI.embeddings`, which returns the whole response of the
  server. A subclass that intercepts requests should override it instead of `embed`.

### Fixed

- The SQLite stores and `SQLiteCatalogue` close every connection after use.
- `ModelAPI` closes its connection when the model server returns an error.
- `resolution="completed"` left the operation of the step pending in the journal, so the run could
  not complete.
- An opaque matching stage that calls a model was counted twice against the budget.
- On Python 3.11, children that ran in parallel could block each other for five seconds, then stop
  with "database is locked".
- The saved request of `ModelAPI.reranker` lacked its response format.

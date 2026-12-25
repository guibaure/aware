# Testing, benchmarking and evaluation

AWARE provides three connected ways to check a workflow. Tests check implementation behaviour. Evaluation compares outputs with references. Benchmark campaigns run and compare named configurations while recording resumable results.

## Test the project

The [contributing guide](../CONTRIBUTING.md#check-your-change) lists the checks that CI runs, what each test folder covers and the coverage threshold. CI runs the tests on Python 3.11 through 3.15.

## Evaluate outputs

An `EvaluationCase` has a stable `case_id`, input, optional reference and `reference_available` flag. Set the flag only when a reference exists. An unlabelled case is unknown; it is not a negative result.

An `EvaluationResult` records the case ID, execution status, prediction and optional named numeric metrics. An evaluator can return `completed`, `abstained`, `rejected`, `empty` or `failed`. Use `binary_metrics` for boolean classification. Use `state_metrics` for completion coverage and averages of custom measurements. `identifier_set_comparison` compares identifier-set outputs across paired configurations.

## Run resumable benchmark campaigns

`BenchmarkRunner` connects evaluation cases to configurations, execution, evaluation, aggregation and a `BenchmarkStore`. The SQLite implementation:

1. fingerprints the dataset cases, workflow, evaluator and configurations;
2. reserves each case before executing it;
3. stores completed results for reuse;
4. marks a reservation without a recorded result as uncertain after interruption.

A new run reuses completed cases. An uncertain case must be resolved with a verified result or an explicit retry. The runner does not silently repeat possibly completed external effects. For a reproducible campaign, give the dataset, workflow, evaluator, case IDs and configuration values stable identities.

SQLite archives outputs before scoring. `BenchmarkRunner.reevaluate` scores them without running the workflow. It keeps recorded execution failures as `failed` rows. It raises an error if a case has neither an output nor a recorded failure.

Use `paired_comparison` for per-case comparisons. `compare_baseline` rejects reports that use different datasets, case sets, workflows or evaluators. `validate_predeployment` checks explicit metric bounds and fails when a required value is missing or undefined.

This benchmark API compares configuration outputs and safely resumes work. It does not claim statistically significant results or provide a general wall-clock performance harness. Record latency, hardware, cache state and model revisions in a separate experiment report. The mathematical example does this in [its performance report](../examples/math_results_pilot/results/performance.json).

## Measure retrieval quality

Matching evaluation needs an ordered list of candidate IDs and known relevant IDs for each query. `recall_at_k` returns the fraction of a query's relevant IDs present in its first K candidates. `precision_at_k` returns the fraction of the first K places that hold a relevant ID, so an empty place counts as wrong. The math pilot averages that fraction equally across 50 problems at K = 1, 10 and 50.

The metric measures retrieval of direct theorem or axiom references in the supplied Lean proof. It does not prove that the declaration is mathematically necessary. An absent annotation remains unknown. The pilot has no held-out split and is not representative of the mathematical literature.

The math pilot saves rankings before scoring. Use `--evaluate-only` with the same state folder to score them without a model or embedding cache.

The full corpus, ranking methods, exact baseline results and embedding-cache experiment are in the [Math Results Pilot](../examples/math_results_pilot/README.md).

A score does not say why a suggestion is wrong. The [theorem agent](../examples/theorem_agent/README.md) adds what is missing for an LLM: it compares the approaches on precision and recall with a margin, keeps 21 theorems out of the tuning, shows each suggestion with the model's reason, its quotes and the result of rule checks, and gives the reviewers' decisions back to the agent as examples.

## Keep reports reproducible

Record the dataset version and hashes, candidate exclusions, query representation, method and parameters, evaluation scope and ranking digests. For vector search, also record the provider, model ID, model revision, embedding dimensions and whether the cache was cold or warm. Apply eligibility constraints before retrieval so excluded records cannot affect corpus statistics or appear in results.

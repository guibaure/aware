"""Compare every approach: top-k precision and recall, and what the reviewers accepted."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

from aware.evaluation import (
    EvaluationCase,
    EvaluationResult,
    ranking_result,
    score_saved_ranking,
    state_metrics,
)
from aware.execution import Journal, digest
from aware.matching import PipelineOutcome
from aware.matching.catalogue import SQLiteCatalogue
from aware.matching.model_api import model_workflow
from aware.objectives import Acceptance, ObjectiveSpec, Observation, assess
from aware.storage import SQLiteBenchmarkStore
from examples.math_results_pilot.pilot import DATA, Pilot, Row, load_pilot, pipeline
from examples.math_results_pilot.run_benchmark import (
    CACHE,
    CACHE_SHA256,
    DEFAULT_ENDPOINT,
    MODEL_ID,
    MODEL_REVISION,
    CountingClient,
)
from examples.theorem_agent.agent import APPROACHES, RESULTS, RULES, find, read_rows

RANKS = (1, 5, 10)
METRICS = tuple(f"{letter}@{k}" for letter in "PR" for k in RANKS)
ENOUGH = 20  # Theorems. The margin itself is unreliable below.
# Families kept for the scores. Once somebody tunes the instructions on them, their scores prove
# nothing. They are the first ones by the SHA-256 of their names, up to ENOUGH theorems. The draw
# left out the families of the first trials, and PFR, whose ten theorems come from one project.
HELD_OUT = frozenset(
    {
        "banach-fixed",
        "basel",
        "bernoulli",
        "cauchy-schwarz",
        "de-moivre",
        "dominated-convergence",
        "euler-totient",
        "fundamental-calculus",
        "galois",
        "hahn-banach",
        "intermediate-value",
        "quadratic-reciprocity",
        "radon-nikodym",
        "rolle",
        "sylow",
        "urysohn",
        "weierstrass",
        "wilson",
        "yoneda",
    }
)
Rankings = Mapping[str, Sequence[str]]


def held_out(pilot: Pilot) -> list[str]:
    return [key for key, row in pilot.problems.items() if row["family_id"] in HELD_OUT]


def embedding_rankings(pilot: Pilot) -> dict[str, Rankings]:
    """Replay the semantic and hybrid rankings from the pilot's committed embeddings."""
    with CACHE.open("rb") as file:
        if file.read(8) == b"version ":
            return {}
    if hashlib.sha256(CACHE.read_bytes()).hexdigest() != CACHE_SHA256:
        raise ValueError("Embedding cache digest mismatch")
    flow = model_workflow(
        CountingClient(DEFAULT_ENDPOINT, offline=True),
        embedding_model=MODEL_ID,
        revision=MODEL_REVISION,
        store=SQLiteCatalogue(CACHE),
        initial=pipeline(True),
        pool_size=50,
    )
    results = flow.run_batch(
        {key: row["formal_type"] for key, row in pilot.results.items()},
        [(key, row["query"]["formal_statement"]) for key, row in pilot.problems.items()],
        excluded_by_id={k: row["candidate_exclusions"] for k, row in pilot.problems.items()},
    )
    semantic: dict[str, Sequence[str]] = {}
    hybrid: dict[str, Sequence[str]] = {}
    for result in results:
        if result.outcome == PipelineOutcome.EXECUTION_FAILED:
            raise RuntimeError(result.error)
        stages = {stage.path: stage.candidate_ids or () for stage in result.stage_snapshots}
        semantic[result.query_id] = stages["retrieval.semantic"]
        hybrid[result.query_id] = stages["retrieval.hybrid"]
    return {"Semantic": semantic, "Hybrid": hybrid}


def score(references: Mapping[str, set[str]], rankings: Rankings) -> dict[str, EvaluationResult]:
    return {
        key: ranking_result(key, ids, references[key], cutoffs=RANKS)
        for key, ids in rankings.items()
    }


def gap(rows: Mapping[str, EvaluationResult], baseline: Mapping[str, EvaluationResult]) -> str:
    """Mean difference in P@10 on the same theorems, in points, with its 95% margin."""
    if len(rows) < ENOUGH:
        return "too few"
    gaps = [100 * (row.metrics["P@10"] - baseline[q].metrics["P@10"]) for q, row in rows.items()]
    margin = 1.96 * statistics.stdev(gaps) / len(gaps) ** 0.5
    return f"{statistics.mean(gaps):+.1f} ± {margin:.1f}"


def table(rows: Sequence[Sequence[str]]) -> str:
    """Lay rows out as a Markdown table that is easy to read in a terminal too."""
    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    rule = ["-" * widths[0], *("-" * (width - 1) + ":" for width in widths[1:])]
    lines = [
        [cell.rjust(width) if i else cell.ljust(width) for i, (cell, width) in enumerate(pairs)]
        for pairs in (tuple(zip(row, widths, strict=True)) for row in (rows[0], rule, *rows[1:]))
    ]
    return "\n".join(f"| {' | '.join(line)} |" for line in lines)


def reviewed(decisions: Sequence[Row], references: Mapping[str, set[str]]) -> str:
    """Say where the reviewers and the known proofs disagree."""
    verdicts = [
        (row["decision"] == "accept", row["result_id"] in references[row["problem_id"]])
        for row in decisions
    ]
    accepted = sum(yes for yes, _ in verdicts)
    return (
        f"Reviewers judged {len(verdicts)} suggestions. They accepted {accepted} "
        f"({verdicts.count((True, False))} not cited by the known proof) and rejected "
        f"{len(verdicts) - accepted} ({verdicts.count((False, True))} cited by it)."
    )


def report(pilot: Pilot, folder: Path = RESULTS, theorems: Collection[str] | None = None) -> str:
    """Return the comparison as a Markdown table, followed by what the reviewers found.

    By default, it covers every theorem.
    """
    references = pilot.references()
    problems = [key for key in pilot.problems if theorems is None or key in theorems]
    idf = {r.query_id: r.candidates.identities for r in pilot.rank(problems, "idf_cosine", 10)}
    overlap = {r.query_id: r.candidates.identities for r in pilot.rank(problems, "overlap", 10)}
    baseline = score(references, idf)
    decisions = [
        row for row in read_rows(folder / "decisions.jsonl") if row["problem_id"] in problems
    ]
    lines = [["Approach", "Theorems", *METRICS, "P@10 against IDF", "Accepted"]]

    def add(name: str, rankings: Rankings, accepted: str = "") -> None:
        rows = score(references, {key: rankings[key] for key in problems if key in rankings})
        cases = [EvaluationCase(key, None, references[key], True) for key in rows]
        summary = state_metrics(cases, list(rows.values()))
        cells = [f"{summary[metric]:.1%}" for metric in METRICS]
        difference = "" if rankings is idf else gap(rows, baseline)
        lines.append([name, str(len(rows)), *cells, difference, accepted])

    add("Shared identifiers", overlap)
    add("IDF", idf)
    # What the strict approaches gain before any model reads anything.
    add(
        "IDF, theorem's library only",
        {
            key: find(pilot, key, pilot.problems[key]["query"]["formal_statement"], True, 10)
            for key in problems
        },
    )
    for name, rankings in embedding_rankings(pilot).items():
        add(name, rankings)
    tried = set()
    for file in sorted((folder / "runs").glob("*.jsonl")):
        entries = read_rows(file)
        if (
            len({r["problem_id"] for r in entries}) != len(entries)
            or len({(r["model"], r["approach"], r["version"]) for r in entries}) > 1
        ):
            raise ValueError(f"Mixed or duplicate runs in {file}")
        runs = [
            run for run in entries if run["problem_id"] in problems and not run.get("simulation")
        ]
        if not runs:
            continue
        keys = {run["run_id"] for run in runs}
        judged = [row["decision"] == "accept" for row in decisions if row["run_id"] in keys]
        tried.add(runs[0]["approach"])
        add(
            f"{APPROACHES[runs[0]['approach']]}, {runs[0]['model']}, {runs[0]['version']}",
            {run["problem_id"]: [s["id"] for s in run["suggestions"]] for run in runs},
            f"{sum(judged)} of {len(judged)}" if judged else "",
        )
    for approach, name in APPROACHES.items():
        if approach not in tried:
            lines.append([f"{name}, not run yet", "0", *[""] * (len(METRICS) + 2)])
    add("*Best possible ranking*", {key: sorted(ids) for key, ids in references.items()})
    return table(lines) + (f"\n\n{reviewed(decisions, references)}" if decisions else "")


def acceptance(row: Row) -> Acceptance:
    """Judge an exported run again with the current rules, without calling a model."""
    observations = tuple(Observation(**item) for item in row["observations"])
    return assess(ObjectiveSpec(**row["objective"]), row, observations, RULES)


def summary(pilot: Pilot, folder: Path = RESULTS) -> str:
    """Return the comparison on every theorem, then on the held-out ones."""
    held = held_out(pilot)
    return (
        f"{report(pilot, folder)}\n\n"
        f"On the {len(held)} held-out theorems only:\n\n{report(pilot, folder, held)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--state-dir", type=Path)
    args = parser.parse_args()
    pilot = load_pilot(DATA)
    if not args.state_dir:
        print(summary(pilot))
        return
    path = args.state_dir / "operations.sqlite3"
    if not path.exists():
        parser.error("Missing journal")
    labels = pilot.references()
    held = held_out(pilot)
    with Journal(path).transaction() as db:
        rows = db.execute(
            "select output,manifest from operations join runs on run=id "
            "where location='export' and output is not null order by run"
        ).fetchall()
    archive = SQLiteBenchmarkStore(args.state_dir / "scores.sqlite3").outputs
    if archive is None:
        parser.error("Incompatible score archive")
    for output, manifest in rows:
        row = json.loads(output)
        key = row["problem_id"]
        spec = json.loads(manifest)
        repetition = spec["settings"]["repetition"]
        configuration = row.get("configuration", row["version"])
        metrics = score_saved_ranking(
            archive,
            ("theorem:" + repetition, configuration, key),
            digest([spec["definition"], pilot.manifest]),
            [s["id"] for s in row["suggestions"]],
            labels.get(key),
            evaluator="pilot-v1",
        ).metrics
        print(
            json.dumps(
                {
                    "evaluator": "pilot-v1",
                    "run": row["run_id"],
                    "case": key,
                    "held_out": key in held,
                    "labelled": labels.get(key) is not None,
                    "configuration": configuration,
                    "repetition": repetition,
                    "simulation": row["simulation"],
                    "metrics": metrics,
                    "acceptance": acceptance(row).verdict,
                    "usage": row["usage"],
                }
            )
        )


if __name__ == "__main__":
    main()

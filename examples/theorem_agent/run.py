"""Ask the model about each theorem, and keep its suggestions for the scores and the review."""

from __future__ import annotations

import argparse
import re
import time
from datetime import UTC, datetime
from pathlib import Path

from aware import RunResult, WorkflowRunner
from examples.math_results_pilot.pilot import DATA, Pilot, Row, load_pilot
from examples.theorem_agent.agent import (
    APPROACHES,
    RESULTS,
    Series,
    State,
    agent_tools,
    append_rows,
    make_runner,
    read_rows,
)
from examples.theorem_agent.evaluate import held_out, summary
from examples.theorem_agent.model import PLACEHOLDER, connect, settings

PAUSES = (5, 20, 60)
DEFAULT = ("rerank-50", "strict-agent")


def advance(runner: WorkflowRunner[State], run_id: str, state: State) -> RunResult[State]:
    """Start a run, or continue it where an earlier command stopped."""
    try:
        result = runner.resume(run_id)
    except KeyError:
        result = runner.start(state, run_id=run_id)
    else:
        if result.status in {"uncertain", "failed"}:
            result = runner.resume(run_id, resolution="retry")
    for pause in PAUSES:
        # Waiting does not mend a wrong key, address or model name.
        if result.status != "uncertain" or re.search(r"HTTP 4(?!08|09|29)", result.error):
            break
        print(f"  {result.error}\n  Next attempt in {pause} seconds.", flush=True)
        time.sleep(pause)
        result = runner.resume(run_id, resolution="retry")
    return result


def run_series(
    pilot: Pilot, series: Series, limit: int | None, runner: WorkflowRunner[State], folder: Path
) -> None:
    """Run one series on the theorems it has not covered yet."""
    file = folder / "runs" / f"{series.label}.jsonl"
    rows = read_rows(file)
    done = {row["problem_id"] for row in rows}
    print(f"{APPROACHES[series.approach]}, {series.model}: {file}")
    # The held-out theorems come last, so that a trial on the first ones leaves them alone.
    held = held_out(pilot)
    for problem_id in sorted(pilot.problems, key=lambda key: key in held)[:limit]:
        if problem_id in done:
            continue
        state = series.start_state(pilot, problem_id)
        result = advance(runner, f"{series.label}:{problem_id}", state)
        if result.state["suggestions"] is None:
            raise SystemExit(
                f"{problem_id} stopped as {result.status}: {result.error}\n"
                "Run the same command to continue."
            )
        row: Row = {
            "run_id": result.run_id,
            "problem_id": problem_id,
            "approach": series.approach,
            "model": series.model,
            "version": series.version,
            "date": datetime.now(UTC).date().isoformat(),
            **{key: result.state[key] for key in ("searches", "suggestions", "usage")},
        }
        append_rows(file, [row])
        rows.append(row)
        print(f"  {problem_id}: {len(row['suggestions'])} suggestions", flush=True)
    read = sum(row["usage"]["prompt_tokens"] for row in rows)
    written = sum(row["usage"]["completion_tokens"] for row in rows)
    if read:
        print(f"  {read:,} tokens read and {written:,} written for {len(rows)} theorems", end="")
        share = len(pilot.problems) / len(rows)
        print(
            f": about {read * share:,.0f} and {written * share:,.0f} for all." if share > 1 else "."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    names = ", ".join(APPROACHES)
    parser.add_argument(
        "approaches",
        nargs="*",
        metavar="approach",
        help=f"among {names}; default: {' '.join(DEFAULT)}",
    )
    parser.add_argument(
        "--limit", type=int, help="run the first theorems only, to try a model at a low cost"
    )
    args = parser.parse_args()
    if unknown := set(args.approaches) - set(APPROACHES):
        parser.error(f"unknown approach {', '.join(sorted(unknown))}; choose among {names}")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    try:
        model, name = connect(settings())
    except ValueError as error:
        parser.error(str(error))
    folder = RESULTS / PLACEHOLDER if name == PLACEHOLDER else RESULTS
    pilot = load_pilot(DATA)
    runner = make_runner(folder, agent_tools(pilot, model, name))
    try:
        for approach in args.approaches or DEFAULT:
            decisions: tuple[Row, ...] = ()
            if approach == "agent-with-decisions":
                decisions = tuple(read_rows(folder / "decisions.jsonl"))
                if not decisions:
                    parser.error("no decision is recorded yet; review some suggestions first")
            run_series(pilot, Series(approach, name, decisions), args.limit, runner, folder)
    except KeyboardInterrupt:
        parser.exit(130, "\nStopped. Run the same command to continue.\n")
    if name == PLACEHOLDER:
        print(
            "\nNo model is set, so a placeholder answered. Its suggestions only serve to try the"
            "\nreview page. To plug a model in, copy .env.example to .env and fill it in."
        )
    else:
        print("\n" + summary(pilot, folder))


if __name__ == "__main__":
    main()

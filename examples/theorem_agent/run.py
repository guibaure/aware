"""Ask the model about each theorem, and keep its suggestions for the scores and the review."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from aware import RunResult, WorkflowRunner, assess
from examples.math_results_pilot.pilot import DATA, Pilot, Row, load_pilot
from examples.theorem_agent.agent import (
    APPROACHES,
    OBJECTIVE,
    RESULTS,
    RULES,
    Series,
    State,
    agent_tools,
    append_rows,
    make_runner,
    qualify,
    read_rows,
)
from examples.theorem_agent.evaluate import held_out, summary
from examples.theorem_agent.model import PLACEHOLDER, connect, settings

DEFAULT = ("rerank-50", "strict-agent")


def advance(
    runner: WorkflowRunner[State], run_id: str, state: State, *, retry: bool = False
) -> RunResult[State]:
    """Start a run, or continue it where an earlier command stopped."""
    try:
        result = runner.resume(run_id)
    except KeyError:
        result = runner.start(state, run_id=run_id)
    else:
        if result.status == "failed" or (result.status == "uncertain" and retry):
            result = runner.resume(run_id, resolution="retry")
    return result


def run_series(
    pilot: Pilot,
    series: Series,
    limit: int | None,
    runner: WorkflowRunner[State],
    folder: Path,
    *,
    retry: bool = False,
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
        result = advance(runner, f"{series.label}:{problem_id}", state, retry=retry)
        if result.state["suggestions"] is None:
            raise SystemExit(
                f"{problem_id} stopped as {result.status}: {result.error}\n"
                "Inspect uncertain calls before using --retry-uncertain."
            )
        row: Row = {
            "run_id": result.run_id,
            "problem_id": problem_id,
            "approach": series.approach,
            "model": series.model,
            "version": series.version,
            "date": datetime.now(UTC).date().isoformat(),
            **{key: result.state[key] for key in ("searches", "suggestions", "usage")},
            "objective": asdict(OBJECTIVE),
            "observations": [],
            "decisions": [],
            "qualifications": qualify(result.state["suggestions"], ()),
            "acceptance": asdict(assess(OBJECTIVE, result.state, (), RULES)),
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
    from aware.config import arguments, resolve

    arguments(parser)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--review", choices=("off", "manual"), default="manual")
    parser.add_argument("--repetition", default="1")
    parser.add_argument(
        "--retry-uncertain",
        action="store_true",
        help="repeat a call that was lost or gave an invalid reply",
    )
    parser.add_argument(
        "--dispute",
        choices=("partial", "wait"),
        default="partial",
        help="with an open objection, deliver the rest or wait for a ruling",
    )
    parser.add_argument(
        "--after", help="replace the runs of this series, such as team-0123456789abcdef"
    )
    parser.add_argument("--reason", default="", help="why --after replaces them")
    args = parser.parse_args()
    if unknown := set(args.approaches) - set(APPROACHES):
        parser.error(f"unknown approach {', '.join(sorted(unknown))}; choose among {names}")
    if not args.repetition.strip():
        parser.error("--repetition must not be empty")
    if bool(args.after) != bool(args.reason.strip()):
        parser.error("--after requires --reason, and the reverse")
    if args.after and len(args.approaches) != 1:
        parser.error("--after requires one approach")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    from examples.theorem_agent import durable

    try:
        options, origins = resolve(vars(args))
        if (
            args.offline
            or args.review == "off"
            or "team" in args.approaches
            or any(v != "default" for v in origins.values())
            or args.repetition != "1"
            or args.dispute != "partial"
            or args.after
        ):
            if "agent-with-decisions" in args.approaches:
                parser.error("Use the review workflow for decisions")
            durable.run(
                options,
                origins,
                args.approaches or list(DEFAULT),
                args.limit,
                args.offline,
                args.review,
                args.repetition,
                args.retry_uncertain,
                args.dispute,
                (args.after, args.reason) if args.after else None,
            )
            return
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
            run_series(
                pilot,
                Series(approach, name, decisions),
                args.limit,
                runner,
                folder,
                retry=args.retry_uncertain,
            )
    except KeyboardInterrupt:
        parser.exit(130, "\nStopped. Inspect uncertain calls before using --retry-uncertain.\n")
    if name == PLACEHOLDER:
        print(
            "\nNo model is set, so a placeholder answered. Its suggestions only serve to try the"
            "\nreview page. To plug a model in, copy .env.example to .env and fill it in."
        )
    else:
        print("\n" + summary(pilot, folder))


if __name__ == "__main__":
    main()

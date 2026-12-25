"""Ask the model about each theorem, and keep its suggestions for the scores and the review."""

from __future__ import annotations

import argparse

from aware.config import arguments, resolve
from examples.theorem_agent import durable
from examples.theorem_agent.agent import APPROACHES, RESULTS

DEFAULT = ("rerank-50", "strict-agent")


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
    arguments(parser)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--review", choices=("off", "manual"))
    parser.add_argument("--repetition")
    parser.add_argument(
        "--retry-uncertain",
        action="store_true",
        help="repeat a call that was lost or gave an invalid reply",
    )
    parser.add_argument(
        "--dispute",
        choices=("partial", "wait"),
        help="with an open objection, deliver the rest or wait for a ruling",
    )
    parser.add_argument(
        "--after", help="replace the runs of this series, such as team-0123456789abcdef"
    )
    parser.add_argument("--reason", default="", help="why --after replaces them")
    args = parser.parse_args()
    if unknown := set(args.approaches) - set(APPROACHES):
        parser.error(f"unknown approach {', '.join(sorted(unknown))}; choose among {names}")
    if args.repetition is not None and not args.repetition.strip():
        parser.error("--repetition must not be empty")
    if bool(args.after) != bool(args.reason.strip()):
        parser.error("--after requires --reason, and the reverse")
    if args.after and len(args.approaches) != 1:
        parser.error("--after requires one approach")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    try:
        options, origins = resolve(vars(args))
        if origins["state_dir"] == "default":
            options["state_dir"] = str(RESULTS)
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
    except ValueError as error:
        parser.error(str(error))
    except KeyboardInterrupt:
        parser.exit(130, "\nStopped. Inspect uncertain calls before using --retry-uncertain.\n")


if __name__ == "__main__":
    main()

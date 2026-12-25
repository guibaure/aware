"""Dismiss or uphold a critic's objection, so that a run that waits for it can continue."""

import argparse
from pathlib import Path

from aware.execution import Journal
from aware.service import ownership
from examples.theorem_agent.agent import RULES
from examples.theorem_agent.durable import rule


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state_dir", type=Path)
    parser.add_argument("run", help="the run, as the command that stopped printed it")
    parser.add_argument("objection", help="the identifier printed beside the objection")
    parser.add_argument("ruling", choices=("dismissed", "upheld"))
    parser.add_argument("--reason", required=True)
    args = parser.parse_args()
    path = args.state_dir / "operations.sqlite3"
    if not path.is_file():
        parser.error("no journal in this folder")
    try:
        with ownership(args.state_dir):
            journal = Journal(path, RULES)
            with journal.transaction() as db:
                row = db.execute("select revision from runs where id=?", (args.run,)).fetchone()
            if not row:
                raise ValueError("Unknown run")
            rule(journal.resume(args.run, row[0]), args.objection, args.ruling, args.reason)
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(f"{args.ruling.capitalize()}. Run the original command to continue.")


if __name__ == "__main__":
    main()

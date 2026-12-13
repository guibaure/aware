# Contributing to AWARE

Thank you for helping. This guide covers what a change needs to be merged.

## Set up

You need Python 3.11 or later and [uv](https://docs.astral.sh/uv/).

```console
git clone https://github.com/guibaure/aware.git
cd aware
uv sync
uv run pre-commit install
git config blame.ignoreRevsFile .git-blame-ignore-revs
```

The last command hides the one-off formatting commit from `git blame`.

## Check your change

CI runs these commands. Run them before you push:

```console
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest --cov
```

- **Style.** Ruff checks and formats the code with a line length of 100.
- **Types.** `mypy --strict` must pass. Prefer a precise type over a cast; use a cast only
  for a value that an earlier check already guarantees.
- **Tests.** Coverage must stay at or above 85 %. `tests/unit/` checks the logic of one
  module, `tests/integration/` checks storage, databases written by earlier versions and
  HTTP, and `tests/examples/` checks the examples. The first two mirror `src/aware/`.
- **Behaviour.** Do not edit an existing test to make it pass. If a test fails, the code is
  the first suspect; say so in your pull request if you believe the test is wrong.

## Branches and pull requests

1. Branch from `dev`, with a prefix that names the kind of change: `feat/<topic>`,
   `fix/<topic>` or `chore/<topic>`.
2. Open the pull request against `dev`, the integration branch.
3. Keep one subject per pull request, and explain why the change is needed.

## Commits

Make one commit per kind of change, so each can be reviewed and reverted on its own.

- Start with a type: `feat`, `fix`, `refactor`, `test`, `docs`, `style`, `ci` or `chore`.
- Write the subject in the imperative, in one line that says what changed.
- Add a body when the reason or the scope is not obvious from the subject.

Example: `fix: keep the idempotency key when an uncertain effect is retried`.

## Design rules

- Keep the library free of runtime dependencies.
- Persist state before you depend on it, as described in
  [docs/architecture.md](docs/architecture.md).
- Add code for a present need. Do not add options or abstractions for imagined ones.

## Reporting problems

Open an issue for a bug or a feature. Report a security problem privately, as described in
[SECURITY.md](SECURITY.md).

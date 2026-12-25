"""Show each suggestion with its reason, evidence and checks, and save who accepts what.

The page runs on this machine only. Saving a review resumes the run that waits for it.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from functools import partial
from html import escape
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from string import Template
from threading import Lock
from typing import Any
from urllib.parse import parse_qs, quote, urlsplit

from aware.execution import Journal, encode
from examples.math_results_pilot.pilot import DATA, Pilot, Row, load_pilot
from examples.theorem_agent.agent import APPROACHES, RESULTS, make_runner, read_rows
from examples.theorem_agent.model import PLACEHOLDER

ROLES = ("analyst", "operator", "user")
PAGE = Template(Path(__file__).with_name("review.html").read_text(encoding="utf8"))
MATHLIB = "https://leanprover-community.github.io/mathlib4_docs/find/?pattern="
AROUND = 100
BANNER = """<p class="banner"><strong>No model has run yet.</strong> A placeholder made these
suggestions, so that you can try this page. To plug a model in, copy <code>.env.example</code> to
<code>.env</code> and fill it in.</p>"""


def passage(text: str, quoted: str, around: int | None = None) -> str:
    """Mark a quote in a text, as HTML. By default, keep the whole text around it."""
    text, quoted = " ".join(text.split()), " ".join(quoted.split())
    before, found, after = text.partition(quoted) if quoted else (text, "", "")
    if around is not None:
        before = "…" + before[-around:] if len(before) > around else before
        after = after[:around] + "…" if len(after) > around else after
    return f"{escape(before)}<mark>{escape(found)}</mark>{escape(after)}"


def verdict(passed: bool, yes: str, no: str) -> str:
    return f'<span class="good">✓ {yes}</span>' if passed else f'<span class="bad">✗ {no}</span>'


class Reviews:
    """The runs of a results folder, and the decisions that people take about them."""

    def __init__(self, pilot: Pilot, folder: Path, reviewer: str, role: str):
        self.pilot = pilot
        self.references = pilot.references()
        self.folder = folder
        self.reviewer = reviewer
        self.role = role
        self.lock = Lock()
        path = folder.parent / "operations.sqlite3"
        self.journal = (
            Journal(path) if path.is_file() and folder.name in ("model", "placeholder") else None
        )

    def runs(self) -> dict[str, Row]:
        if self.journal:
            with self.journal.transaction() as db:
                rows = db.execute(
                    "select output from operations where location='export' and output is not null"
                )
                return {
                    row["run_id"]: row
                    for row in (json.loads(item[0]) for item in rows)
                    if row["review"] == "manual"
                    and row["simulation"] == (self.folder.name == "placeholder")
                }
        files = sorted((self.folder / "runs").glob("*.jsonl"))
        return {
            row["run_id"]: row
            for file in files
            for row in read_rows(file)
            if row.get("review") != "off"
        }

    def decisions(self) -> dict[str, dict[str, Row]]:
        """Return the saved decisions, by run and then by declaration."""
        saved: dict[str, dict[str, Row]] = {}
        if self.journal:
            keys = self.runs()
            with self.journal.transaction() as db:
                if not db.execute(
                    "select 1 from sqlite_master where type='table' and name='reviews'"
                ).fetchone():
                    return saved
                for key, items in db.execute("select run,rows from reviews"):
                    if key in keys:
                        saved[key] = {item["result_id"]: item for item in json.loads(items)}
            return saved
        for row in read_rows(self.folder / "decisions.jsonl"):
            saved.setdefault(row["run_id"], {})[row["result_id"]] = row
        return saved

    def save(self, run: Row, form: Mapping[str, list[str]]) -> None:
        """Approve the run that waits for its review, with one decision per suggestion."""
        decisions = []
        for number, suggestion in enumerate(run["suggestions"], 1):
            decision = form.get(f"decision-{number}", [""])[0]
            if decision not in {"accept", "reject"}:
                raise ValueError(f"Accept or reject suggestion {number}.")
            decisions.append(
                {
                    "run_id": run["run_id"],
                    "problem_id": run["problem_id"],
                    "result_id": suggestion["id"],
                    "decision": decision,
                    "note": form.get(f"note-{number}", [""])[0].strip(),
                    "reviewer": self.reviewer,
                    "role": self.role,
                    "decided_at": datetime.now(UTC).isoformat(timespec="seconds"),
                }
            )
        key = run["run_id"]
        if run.get("review") == "off":
            raise ValueError("Review disabled")
        if "simulation" in run:
            journal = self.journal
            if journal is None or key not in self.runs():
                raise ValueError("Missing review run")
            with journal.transaction() as db:
                db.execute("create table if not exists reviews(run text primary key,rows text)")
                stored = db.execute(
                    "select output from operations where run=? and location='export'", (key,)
                ).fetchone()
                if not stored or json.loads(stored[0]) != run:
                    raise ValueError("Run mismatch")
                if not db.execute(
                    "insert or ignore into reviews values(?,?)", (key, encode(decisions))
                ).rowcount:
                    raise ValueError("Already reviewed")
            keys = self.runs()
            with journal.transaction() as db:
                rows = db.execute("select rows from reviews order by run")
                path = self.folder / "decisions.jsonl"
                temp = path.with_suffix(".tmp")
                temp.write_text(
                    "".join(
                        encode(item) + "\n"
                        for row in rows
                        for item in json.loads(row[0])
                        if item["run_id"] in keys
                    ),
                    encoding="utf8",
                )
                temp.replace(path)
            return
        runner = make_runner(self.folder)
        with self.lock:
            if key in self.decisions():
                raise ValueError("Somebody already reviewed this run.")
            try:
                result = runner.resume(key)
            except KeyError:
                # The run took place on another machine, which shared its record only.
                state = {"suggestions": run["suggestions"], "decisions": None}
                result = runner.start(state, run_id=key)
            if result.status == "uncertain":  # An earlier save stopped half-way: finish it.
                result = runner.resume(key, resolution="retry")
            else:
                state = {**result.state, "decisions": decisions}
                result = runner.resume(key, approve=True, edited_state=state)
        if result.status != "completed":
            raise RuntimeError(result.error)

    def next_run(self) -> str | None:
        saved = self.decisions()
        waiting = (key for key, run in self.runs().items() if run["suggestions"])
        return next((key for key in waiting if key not in saved), None)

    def index(self) -> str:
        saved = self.decisions()
        runs = self.runs()
        rows = []
        for key, run in runs.items():
            problem = self.pilot.problems[run["problem_id"]]
            failed = sum(not passed for s in run["suggestions"] for passed in s["checks"].values())
            if key in saved:
                judged = list(saved[key].values())
                accepted = sum(row["decision"] == "accept" for row in judged)
                state = f"{accepted} of {len(judged)} accepted by {escape(judged[0]['reviewer'])}"
            else:
                state = "To review" if run["suggestions"] else "No suggestion"
            rows.append(
                f'<tr><td><a href="{address(key)}">{escape(problem["declaration_name"])}</a>'
                f'<br><span class="soft" lang="fr">{escape(problem["title_fr"])}</span></td>'
                f"<td>{series(run)}</td><td>{failed}</td><td>{state}</td></tr>"
            )
        if not rows:
            return (
                "<h1>Nothing to review yet</h1><p>Run the agent first, then reload this page.</p>"
            )
        following = self.next_run()
        start = (
            f'<a class="button" href="{address(following)}">Review the next one</a>'
            if following
            else "<p>Everything is reviewed.</p>"
        )
        return (
            f"<h1>{len(saved)} of {len(runs)} runs reviewed</h1>{start}"
            "<table><tr><th>Theorem</th><th>Approach</th><th>Failed checks</th><th>Review</th></tr>"
            f"{''.join(rows)}</table>"
        )

    def page(self, run: Row) -> str:
        problem = self.pilot.problems[run["problem_id"]]
        saved = self.decisions().get(run["run_id"])
        searches = "".join(f"<li><code>{escape(text)}</code></li>" for text in run["searches"])
        cards = "".join(
            self.card(number, suggestion, problem, (saved or {}).get(suggestion["id"]))
            for number, suggestion in enumerate(run["suggestions"], 1)
        )
        head = (
            f"<h1>{escape(problem['declaration_name'])}</h1>"
            f'<p><span lang="fr">{escape(problem["query"]["summary_fr"])}</span><br>'
            f'<span class="soft">{escape(run["problem_id"])}, {series(run)}</span></p>'
            f"<details open><summary>Statement of the theorem</summary>"
            f"<pre>{escape(problem['query']['formal_statement'])}</pre></details>"
        )
        if searches:
            head += f"<details><summary>What it searched for</summary><ol>{searches}</ol></details>"
        if not run["suggestions"]:
            return head + "<p>The model submitted no suggestion.</p>"
        if saved is None:
            return (
                f"{head}<p>Accept a declaration that would help to prove the theorem. Once you "
                "save, the page shows those that the known proof cites.</p>"
                f'<form method="post" action="{address(run["run_id"])}">{cards}'
                '<button class="button">Save the decisions</button></form>'
            )
        given = {suggestion["id"] for suggestion in run["suggestions"]}
        missed = sorted(
            self.pilot.results[key]["declaration_name"]
            for key in self.references[run["problem_id"]] - given
        )
        names = "".join(f"<li><code>{escape(name)}</code></li>" for name in missed)
        following = self.next_run()
        link = f'<a class="button" href="{address(following)}">Next one</a>' if following else ""
        return (
            f"{head}{cards}<h2>What it missed</h2><details>"
            f"<summary>Other declarations that the proof cites: {len(missed)}</summary>"
            f"<ul>{names}</ul></details>{link}"
        )

    def card(self, number: int, suggestion: Row, problem: Row, decision: Row | None) -> str:
        declaration = self.pilot.results.get(suggestion["id"], {})
        name = str(declaration.get("declaration_name", suggestion["id"]))
        checks = suggestion["checks"]
        texts = {
            "theorem": problem["query"]["formal_statement"],
            "declaration": declaration.get("formal_type", ""),
        }
        rows = [("Reason", escape(suggestion["reason"]))]
        for place, text in texts.items():
            quoted, found = suggestion[f"{place}_quote"], checks[f"{place}_quote"]
            shown = passage(text, quoted, AROUND) if found else escape(quoted or "(no quote)")
            status = verdict(found, "Found word for word", "Not found")
            rows.append((f"Quote of the {place}", f"{status}<br><code>{shown}</code>"))
        rules = (
            verdict(checks["candidate"], "Among the candidates", "Not among the candidates"),
            verdict(checks["same_library"], "Same library version", "Another library version"),
        )
        rows.append(("Rules", "<br>".join(rules)))
        link = whole = ""
        if declaration:
            marked = passage(texts["declaration"], suggestion["declaration_quote"])
            whole = f"<details><summary>Whole declaration</summary><pre>{marked}</pre></details>"
            if not declaration["module"].startswith("PFR"):
                link = f'<a href="{MATHLIB}{quote(name)}#doc" rel="noreferrer">Mathlib docs</a>'
        listed = "".join(f"<dt>{term}</dt><dd>{html}</dd>" for term, html in rows)
        cited = suggestion["id"] in self.references[problem["id"]]
        return (
            f'<section class="card"><h3>{number}. <code>{escape(name)}</code>{link}</h3>'
            f"<dl>{listed}</dl>{whole}{outcome(decision, cited) if decision else choice(number)}"
            "</section>"
        )


def choice(number: int) -> str:
    options = "".join(
        f'<label><input type="radio" name="decision-{number}" value="{value}" required> '
        f"{value.capitalize()}</label>"
        for value in ("accept", "reject")
    )
    return (
        f"<fieldset><legend>Decision on suggestion {number}</legend>{options}"
        f'<input type="text" name="note-{number}" maxlength="300" aria-label="Note"'
        ' placeholder="Note, optional"></fieldset>'
    )


def outcome(decision: Row, cited: bool) -> str:
    """Tell what the known proof does, but only once somebody has decided without knowing it."""
    given = "Accepted" if decision["decision"] == "accept" else "Rejected"
    note = f": {decision['note']}" if decision["note"] else ""
    return (
        f"<p><strong>{given}</strong> by {escape(decision['reviewer'] + ', ' + decision['role'])}"
        f"{escape(note)}<br>The known proof {'cites it' if cited else 'does not cite it'}.</p>"
    )


def address(run_id: str) -> str:
    return "/run?id=" + quote(run_id, safe="")


def series(run: Row) -> str:
    return escape(f"{APPROACHES[run['approach']]}, {run['model']}")


class Handler(BaseHTTPRequestHandler):
    def __init__(self, reviews: Reviews, *args: Any):
        self.reviews = reviews
        super().__init__(*args)

    def reply(self, status: HTTPStatus, main: str) -> None:
        body = PAGE.substitute(
            title="Review of the theorem agent",
            reviewer=escape(f"{self.reviews.reviewer}, {self.reviews.role}"),
            banner=BANNER if self.reviews.folder.name == PLACEHOLDER else "",
            main=main,
        ).encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; base-uri 'none'; "
            "frame-ancestors 'none'",
        )
        self.end_headers()
        self.wfile.write(body)

    def requested_run(self) -> Row | None:
        url = urlsplit(self.path)
        key = parse_qs(url.query).get("id", [""])[0]
        return self.reviews.runs().get(key) if url.path == "/run" else None

    def is_local(self) -> bool:
        """Refuse a site that reaches this server under a name of its own."""
        host = self.headers.get("Host", "").rpartition(":")[0]
        return host in {"127.0.0.1", "localhost"}

    def do_GET(self) -> None:
        if not self.is_local():
            self.reply(HTTPStatus.FORBIDDEN, "<h1>Unknown host</h1>")
        elif self.path == "/":
            self.reply(HTTPStatus.OK, self.reviews.index())
        elif run := self.requested_run():
            self.reply(HTTPStatus.OK, self.reviews.page(run))
        else:
            self.reply(HTTPStatus.NOT_FOUND, "<h1>Page not found</h1>")

    def do_POST(self) -> None:
        # Another site open in the browser could post a form here, but not under this origin.
        if not self.is_local() or self.headers.get("Origin") != f"http://{self.headers['Host']}":
            self.reply(HTTPStatus.FORBIDDEN, "<h1>This form belongs to another site</h1>")
            return
        run = self.requested_run()
        if run is None:
            self.reply(HTTPStatus.NOT_FOUND, "<h1>Page not found</h1>")
            return
        form = parse_qs(self.rfile.read(int(self.headers["Content-Length"])).decode())
        try:
            self.reviews.save(run, form)
        except (ValueError, RuntimeError) as error:
            self.reply(HTTPStatus.CONFLICT, f"<h1>Not saved</h1><p>{escape(str(error))}</p>")
            return
        self.send_response(HTTPStatus.SEE_OTHER)
        self.send_header("Location", address(run["run_id"]))
        self.send_header("Content-Length", "0")
        self.end_headers()


def make_server(reviews: Reviews, port: int) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, reviews))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviewer", required=True, help="name to save with your decisions")
    parser.add_argument("--role", choices=ROLES, required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--state-dir", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    folder = RESULTS if any((RESULTS / "runs").glob("*.jsonl")) else RESULTS / PLACEHOLDER
    if args.state_dir:
        folder = args.state_dir / ("placeholder" if args.offline else "model")
    reviews = Reviews(load_pilot(DATA), folder, args.reviewer, args.role)
    with make_server(reviews, args.port) as server:
        print(f"Open http://127.0.0.1:{args.port} in your browser. Press Ctrl-C to stop.")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped.")


if __name__ == "__main__":
    main()

import hashlib
import json
import re
import shutil
import subprocess
import sys
from dataclasses import replace
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import urlencode

import pytest

from aware.config import resolve
from aware.execution import ExecutionManifest, Journal, OperationResult
from aware.matching.model_api import ModelAPI
from examples.math_results_pilot.pilot import DATA, load_pilot, symbols
from examples.theorem_agent import durable, run
from examples.theorem_agent.agent import (
    FIRST_VERSIONS,
    OBJECTIVE,
    REPLIES,
    RESULTS,
    RULES,
    Series,
    find,
    parse_call,
    read_rows,
    reviewed_examples,
)
from examples.theorem_agent.evaluate import ENOUGH, HELD_OUT, held_out, report, summary
from examples.theorem_agent.model import SETTINGS, Placeholder, connect, settings
from examples.theorem_agent.review import Reviews, address, make_server, saved_decisions

REPOSITORY = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def no_settings(monkeypatch):
    for name in SETTINGS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="module")
def pilot():
    return load_pilot(DATA)


class Scripted:
    """Answers with prepared replies. An exception among them is raised."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen = []

    def chat(self, model, messages, **options):
        self.seen.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        text = reply if isinstance(reply, str) else json.dumps(reply)
        usage = {"prompt_tokens": 10, "completion_tokens": 1}
        return {"choices": [{"message": {"content": text}}], "usage": usage}


def suggestion(result_id, theorem_quote="", declaration_quote="", reason="Because."):
    return {
        "id": result_id,
        "reason": reason,
        "theorem_quote": theorem_quote,
        "declaration_quote": declaration_quote,
    }


def start(pilot, folder, model, problem="math-001", series=None):
    series = series or Series("agent", "m")
    options, origins = resolve({}, {}, None)
    journal = Journal(folder / "operations.sqlite3", RULES)
    session = journal.open(
        f"{series.label}:{problem}", ExecutionManifest(series.version, options, origins, OBJECTIVE)
    )

    def execute(op):
        raw = model.chat(**op.inputs)
        return OperationResult(raw, raw.get("usage", {}))

    return SimpleNamespace(state=durable.single(pilot, problem, series, session, execute))


def execute(pilot, folder, model, series, limit, retry=False):
    options, origins = resolve({"state_dir": str(folder)}, {}, None)
    with (
        patch.object(durable, "load_pilot", return_value=pilot),
        patch.object(durable, "connect", return_value=(model, series.model)),
        patch.object(durable, "summary", return_value=""),
    ):
        durable.run(options, origins, [series.approach], limit, False, None, None, retry)


def append_rows(file, rows):
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("a", encoding="utf8") as target:
        for row in rows:
            print(json.dumps(row), file=target)


def answers(result):
    """The JSON that the model received after each of its replies."""
    return [json.loads(m["content"]) for m in result.state["messages"][3::2]]


def test_settings_come_from_the_file_then_from_the_environment(tmp_path, monkeypatch):
    file = tmp_path / ".env"
    assert settings(file) == dict.fromkeys(SETTINGS, "")
    file.write_text(
        "\ufeff# MODEL_API_KEY=commented\nMODEL_BASE_URL = https://example.org/v1\n"
        "MODEL_API_KEY='from=file'  # a comment\nOTHER=ignored\n\n",
        encoding="utf8",
    )
    assert settings(file) == {
        "MODEL_BASE_URL": "https://example.org/v1",
        "MODEL_API_KEY": "from=file",
        "AGENT_MODEL": "",
    }
    monkeypatch.setenv("MODEL_API_KEY", "from environment")
    assert settings(file)["MODEL_API_KEY"] == "from environment"


def test_the_placeholder_answers_until_a_model_is_set(tmp_path):
    template = tmp_path / ".env"
    shutil.copy(REPOSITORY / ".env.example", template)
    model, name = connect(settings(template))
    assert isinstance(model, Placeholder) and name == "placeholder"


def test_settings_name_what_is_missing():
    hosted = {"MODEL_BASE_URL": "https://example.org/v1", "MODEL_API_KEY": "", "AGENT_MODEL": ""}
    with pytest.raises(ValueError, match="MODEL_API_KEY and AGENT_MODEL"):
        connect(hosted)
    with pytest.raises(ValueError, match="MODEL_BASE_URL"):
        connect({"MODEL_BASE_URL": "", "MODEL_API_KEY": "secret", "AGENT_MODEL": "m"})
    model, name = connect({**hosted, "MODEL_API_KEY": "secret", "AGENT_MODEL": "m"})
    assert isinstance(model, ModelAPI) and name == "m"
    assert "secret" not in repr(model)
    local = {"MODEL_BASE_URL": "http://127.0.0.1:11434/v1", "MODEL_API_KEY": "", "AGENT_MODEL": "m"}
    assert connect(local)[1] == "m"


@pytest.mark.parametrize("name,ignored", [(".env", True), (".env.example", False)])
def test_git_ignores_the_key(name, ignored):
    git = shutil.which("git")
    if git is None or not (REPOSITORY / ".git").exists():
        pytest.skip("not a Git checkout")
    done = subprocess.run([git, "check-ignore", "-q", name], cwd=REPOSITORY)
    assert done.returncode == (0 if ignored else 1)


@pytest.mark.parametrize("approach", ["rerank", "agent"])
def test_the_placeholder_runs_until_the_review(pilot, tmp_path, approach):
    series = Series(approach, "placeholder")
    model = Placeholder()
    execute(pilot, tmp_path, model, series, 2)
    folder = tmp_path / "placeholder"
    (file,) = (folder / "runs").glob("*.jsonl")
    rows = read_rows(file)
    assert [row["problem_id"] for row in rows] == ["math-001", "math-002"]
    idf = [hit.id for hit in pilot.search("math-001", top_k=10)]
    assert [s["id"] for s in rows[0]["suggestions"]] == idf
    assert all(s["reason"].startswith("Placeholder") for s in rows[0]["suggestions"])
    assert len(rows[0]["searches"]) == (approach == "agent")
    reviews = Reviews(pilot, folder, "Ada", "analyst")
    assert reviews.next_run() == rows[0]["run_id"]
    assert rows[0]["review"] == "manual"
    assert "Save the decisions" in reviews.page(rows[0])
    # Neither command needs another reply.
    model.chat = Scripted().chat
    execute(pilot, tmp_path, model, series, 2)
    assert read_rows(file) == rows
    file.unlink()
    execute(pilot, tmp_path, model, series, 2)
    assert read_rows(file) == rows


def test_the_model_hears_about_its_mistakes(pilot, tmp_path):
    problem = pilot.problems["math-045"]
    excluded = problem["candidate_exclusions"][0]
    text = problem["query"]["formal_statement"] + " Polynomial.nothing"
    model = Scripted(
        f"I start from {{F : Type u}}.\n```json\n{json.dumps({'search': text})}\n```",
        "",
        {"delete": "everything"},
        '{"search": "Finset.sum"} then {"submit": []}',
        {"search": ["Finset.sum"]},
        {"read": [excluded]},
        {"submit": [suggestion("a"), suggestion("a")]},
        {"submit": [suggestion("a")]},
    )
    result = start(pilot, tmp_path, model, "math-045")
    first, *errors = answers(result)
    assert len(first["results"]) == 20 and excluded not in str(first)
    assert first["not_in_the_catalogue"][-1] == "Polynomial.nothing"
    assert [list(error) for error in errors] == [["error", "replies_left"]] * 6
    assert [error["replies_left"] for error in errors] == [8, 7, 6, 5, 4, 3]
    assert result.state["searches"] == [text]
    assert [s["id"] for s in result.state["suggestions"]] == ["a"]
    assert result.state["usage"] == {"prompt_tokens": 80, "completion_tokens": 8}
    assert all(message["content"] for messages in model.seen for message in messages)


def test_a_model_that_never_submits_suggests_nothing(pilot, tmp_path):
    model = Scripted(*["No idea."] * 20)
    result = start(pilot, tmp_path, model)
    assert len(model.seen) == REPLIES
    assert result.state["suggestions"] == []


def test_checks_show_what_is_wrong(pilot, tmp_path):
    problem = pilot.problems["math-045"]
    theorem = problem["query"]["formal_statement"]
    own, other = (
        next(k for k, r in pilot.results.items() if (r["source_id"] == problem["source_id"]) is own)
        for own in (True, False)
    )
    text = pilot.results[own]["formal_type"]
    rows = [
        suggestion(own, theorem[5:40].replace(" ", "\n  "), text[:20]),
        suggestion(other, "not in the theorem", text[:5] + " … " + text[-5:]),
        suggestion("result-invented", theorem[:20]),
        suggestion(problem["candidate_exclusions"][0], theorem[:20]),
    ]
    result = start(pilot, tmp_path, Scripted({"submit": rows}), "math-045")
    good, wrong, invented, hidden = (s["checks"] for s in result.state["suggestions"])
    assert all(good.values())
    assert wrong == {
        "candidate": True,
        "theorem_quote": False,
        "declaration_quote": False,
        "same_library": False,
    }
    assert not invented["candidate"] and not invented["declaration_quote"]
    assert not hidden["candidate"]


def test_a_strict_agent_submits_only_what_it_was_shown(pilot, tmp_path):
    theorem = pilot.problems["math-045"]["query"]["formal_statement"]
    first, second = find(pilot, "math-045", theorem, strict=True)[:2]
    remembered = suggestion("Nat.Prime.two_le")
    model = Scripted(
        {"submit": [remembered]},
        {"read": [first]},
        {"search": theorem},
        {"submit": [suggestion(first), remembered]},
        {"read": [first]},
        {"submit": [suggestion(second), suggestion(first)]},
    )
    result = start(pilot, tmp_path, model, "math-045", Series("strict-agent", "m"))
    too_early, unread, found, refused, read = answers(result)
    assert too_early["refused"] == refused["refused"] == ["Nat.Prime.two_le"]
    assert "error" in unread
    assert [hit["id"] for hit in found["results"]][:2] == [first, second]
    assert [hit["id"] for hit in read["results"]] == [first]
    assert [s["id"] for s in result.state["suggestions"]] == [second, first]


def test_the_last_reply_keeps_the_ids_that_were_shown(pilot, tmp_path):
    theorem = pilot.problems["math-045"]["query"]["formal_statement"]
    first = find(pilot, "math-045", theorem, strict=True)[0]
    submit = {"submit": [suggestion("Nat.Prime.two_le"), suggestion(first)]}
    model = Scripted({"search": theorem}, *["No idea."] * (REPLIES - 2), submit)
    result = start(pilot, tmp_path, model, "math-045", Series("strict-agent", "m"))
    assert len(model.seen) == REPLIES
    assert [s["id"] for s in result.state["suggestions"]] == [first]


@pytest.mark.parametrize("approach", ["strict-agent", "agent-with-decisions"])
@pytest.mark.parametrize("problem", ["math-001", "math-045"])
def test_a_strict_agent_searches_one_library(pilot, tmp_path, approach, problem):
    row = pilot.problems[problem]
    words = {True: set(), False: set()}
    for result in pilot.results.values():
        words[result["source_id"] == row["source_id"]] |= symbols(result["formal_type"])
    elsewhere = min(words[False] - words[True])
    text = f"{row['query']['formal_statement']} {elsewhere}"
    submit = {"submit": [suggestion(find(pilot, problem, text, strict=True)[0])]}
    model = Scripted({"search": text}, submit)
    result = start(pilot, tmp_path, model, problem, Series(approach, "m"))
    (found,) = answers(result)
    ids = {hit["id"] for hit in found["results"]}
    assert len(ids) == 20 and not ids & set(row["candidate_exclusions"])
    assert {pilot.results[i]["source_id"] for i in ids} == {row["source_id"]}
    assert elsewhere in found["not_in_the_catalogue"]
    assert len(result.state["suggestions"]) == 1


def test_rerank_50_chooses_among_fifty_declarations_of_one_library(pilot, tmp_path):
    series = Series("rerank-50", "m")
    system, user = series.start_state(pilot, "math-001")["messages"]
    ids = [row["id"] for row in json.loads(user["content"])["candidates"]]
    assert len(ids) == 50 and "gives 50 candidates" in system["content"]
    source = pilot.problems["math-001"]["source_id"]
    assert {pilot.results[i]["source_id"] for i in ids} == {source}
    model = Scripted({"submit": [suggestion("a")]}, {"submit": [suggestion(ids[-1])]})
    result = start(pilot, tmp_path, model, series=series)
    assert [s["id"] for s in result.state["suggestions"]] == [ids[-1]]


def test_the_first_versions_still_match_their_published_runs():
    published = [read_rows(file)[0] for file in (RESULTS / "runs").glob("*.jsonl")]
    first = [row for row in published if row["approach"] in FIRST_VERSIONS]
    assert {row["approach"] for row in first} == set(FIRST_VERSIONS)
    for row in first:
        assert Series(row["approach"], row["model"]).version == row["version"]


def test_parse_call_needs_exactly_one_call():
    assert parse_call('{F : Type} {} {"read": ["a"]}', ["read"]) == {"tool": "read", "value": ["a"]}
    for text in ("", '{"read": 1, "search": 2}', '{"search": "x"}', '{"read": 1} {"read": 2}', "{"):
        with pytest.raises(ValueError, match="one JSON object"):
            parse_call(text, ["read"])


def test_a_failed_call_requires_explicit_retry_from_the_last_checkpoint(pilot, tmp_path):
    busy = RuntimeError("Model endpoint returned HTTP 429: slow down")
    submit = {"submit": [suggestion("a")]}
    model = Scripted({"search": "Finset.sum"}, busy, TimeoutError("late"), submit)
    series = Series("agent", "m")
    with pytest.raises(SystemExit, match="slow down"):
        execute(pilot, tmp_path, model, series, 1)
    with pytest.raises(SystemExit, match="slow down"):
        execute(pilot, tmp_path, model, series, 1)
    assert len(model.seen) == 2
    with pytest.raises(SystemExit, match="late"):
        execute(pilot, tmp_path, model, series, 1, retry=True)
    execute(pilot, tmp_path, model, series, 1, retry=True)
    assert [len(messages) for messages in model.seen] == [2, 4, 4, 4]
    (file,) = (tmp_path / "runs").glob("*.jsonl")
    assert len(read_rows(file)) == 1


def test_a_wrong_key_stops_at_once_and_the_next_command_continues(pilot, tmp_path):
    refused = RuntimeError("Model endpoint returned HTTP 401: wrong key")
    model = Scripted({"search": "Finset.sum"}, refused, {"submit": [suggestion("a")]})
    series = Series("agent", "m")
    with pytest.raises(SystemExit, match=r"math-001 stopped as uncertain: .*wrong key"):
        execute(pilot, tmp_path, model, series, 1)
    assert len(model.seen) == 2
    execute(pilot, tmp_path, model, series, 1, retry=True)
    assert len(model.seen) == 3


def decide(problem, result_id, decision="accept", label="x"):
    return {
        "run_id": f"{label}:{problem}",
        "problem_id": problem,
        "result_id": result_id,
        "decision": decision,
        "note": "why",
    }


def test_the_agent_learns_from_other_families_only(pilot, tmp_path):
    ids = list(pilot.results)
    family = pilot.problems["math-001"]["family_id"]
    others = [k for k, p in pilot.problems.items() if p["family_id"] != family][:5]
    rows = [decide(problem, ids[0], "reject") for problem in ("math-001", "math-002", *others)]
    rows.append(decide(others[0], "result-invented"))
    examples = reviewed_examples(pilot, "math-001", rows)
    assert len(examples) == 3
    hidden = [
        pilot.problems[k]["query"]["formal_statement"][:400] for k in ("math-001", "math-002")
    ]
    assert not any(example["theorem"].startswith(text) for example in examples for text in hidden)
    assert [d["decision"] for example in examples for d in example["decisions"]] == ["reject"] * 3
    learning = Series("agent-with-decisions", "m", tuple(rows))
    model = Scripted({"submit": [suggestion("a")]})
    # The strict agent refuses the unseen id and asks for another reply.
    with pytest.raises(IndexError, match="pop from empty list"):
        start(pilot, tmp_path, model, series=learning)
    assert json.loads(model.seen[0][1]["content"])["reviewed_examples"] == examples
    assert learning.version != Series("agent-with-decisions", "m", tuple(rows[:3])).version


def test_report(pilot, tmp_path):
    references = pilot.references()
    problem = next(key for key, ids in references.items() if len(ids) >= 10)
    cited = sorted(references[problem])[:5]
    wrong = next(key for key in pilot.results if key not in references[problem])
    row = {"approach": "agent", "model": "m", "version": "v", "problem_id": problem}
    row |= {"run_id": f"x:{problem}", "suggestions": [suggestion(i) for i in (*cited, wrong)]}
    append_rows(tmp_path / "runs" / "x.jsonl", [row])
    append_rows(
        tmp_path / "decisions.jsonl",
        [decide(problem, wrong), decide(problem, cited[0]), decide(problem, cited[1], "reject")],
    )
    text = report(pilot, tmp_path)
    cells = {
        line[0]: line[1:]
        for line in (re.split(r"\s*\|\s*", row.strip("| ")) for row in text.splitlines())
    }
    # The README of the pilot gives the same recalls.
    assert cells["IDF"][:7] == ["50", "72.0%", "40.4%", "27.4%", "12.6%", "25.6%", "28.8%"]
    assert cells["Shared identifiers"][6] == "25.4%"
    if "Hybrid" in cells:  # Needs the embeddings, which Git LFS holds.
        assert cells["Semantic"][6] == "25.3%" and cells["Hybrid"][6] == "30.0%"
    assert cells["LLM agent, m, v"][:4] == ["1", "100.0%", "100.0%", "50.0%"]
    assert cells["LLM agent, m, v"][-1] == "2 of 3"
    # One theorem cannot tell two approaches apart, so it gets no margin.
    assert cells["Shared identifiers"][7] == "-7.0 ± 2.9"
    assert cells["LLM agent, m, v"][7] == "too few"
    assert "LLM choosing from IDF's first 20, not run yet" in cells
    assert "accepted 2 (1 not cited by the known proof) and rejected 1 (1 cited by it)" in text


def test_held_out_families_were_drawn_without_looking_at_the_scores(pilot):
    families = {row["family_id"] for row in pilot.problems.values()}
    seen = {pilot.problems[key]["family_id"] for key in ("math-001", "math-002", "math-003")}
    draw = sorted(
        families - seen - {"pfr-project"}, key=lambda name: hashlib.sha256(name.encode()).digest()
    )
    held = held_out(pilot)
    assert set(draw[: len(HELD_OUT)]) == HELD_OUT
    last = sum(row["family_id"] == draw[len(HELD_OUT) - 1] for row in pilot.problems.values())
    assert len(held) - last < ENOUGH <= len(held)


def test_a_trial_leaves_the_held_out_theorems_alone(pilot, tmp_path):
    held = held_out(pilot)[0]
    two = replace(pilot, problems={key: pilot.problems[key] for key in (held, "math-001")})
    series = Series("rerank", "placeholder")
    execute(two, tmp_path, Placeholder(), series, 1)
    (file,) = (tmp_path / "placeholder/runs").glob("*.jsonl")
    assert [row["problem_id"] for row in read_rows(file)] == ["math-001"]
    execute(two, tmp_path, Placeholder(), series, None)
    assert [row["problem_id"] for row in read_rows(file)] == ["math-001", held]


def test_the_held_out_theorems_get_a_comparison_of_their_own(pilot, tmp_path):
    held = held_out(pilot)
    row = {"approach": "agent", "model": "m", "version": "v", "suggestions": []}
    keys = ("math-001", held[0])
    append_rows(
        tmp_path / "runs" / "x.jsonl", [{**row, "problem_id": k, "run_id": f"x:{k}"} for k in keys]
    )
    append_rows(tmp_path / "decisions.jsonl", [decide(key, "a") for key in keys])
    text = report(pilot, tmp_path, held)
    theorems = {
        line[0]: line[1]
        for line in (re.split(r"\s*\|\s*", row.strip("| ")) for row in text.splitlines()[:-2])
    }
    assert theorems["IDF"] == theorems["*Best possible ranking*"] == "21"
    assert theorems["LLM agent, m, v"] == "1"
    assert "Reviewers judged 1 suggestions" in text
    assert summary(pilot, tmp_path).endswith(f"held-out theorems only:\n\n{text}")


def test_the_comparison_shows_what_one_library_brings_without_a_model(pilot, tmp_path):
    (row,) = (line for line in report(pilot, tmp_path).splitlines() if "library only" in line)
    assert re.split(r"\s*\|\s*", row.strip("| "))[1:5] == ["50", "72.0%", "41.6%", "28.8%"]


@pytest.fixture
def site(pilot, tmp_path):
    rows = [
        suggestion("result-invented", "<b>quote</b>", reason="<script>alert(1)</script>"),
        suggestion(next(iter(pilot.results)), "∀", "∀"),
    ]
    model = Scripted({"submit": rows}, {"submit": rows})
    execute(pilot, tmp_path, model, Series("agent", "m"), 2)
    with make_server(Reviews(pilot, tmp_path, "Ada <i>", "analyst"), 0) as server:
        thread = Thread(target=server.serve_forever, args=(0.01,))
        thread.start()

        def request(method, path, form=None, **headers):
            connection = HTTPConnection("127.0.0.1", server.server_port, timeout=10)
            host = f"127.0.0.1:{server.server_port}"
            sent = {"Host": host, "Origin": f"http://{host}", **headers}
            connection.request(method, path, urlencode(form or {}), sent)
            response = connection.getresponse()
            body = response.read().decode()
            connection.close()
            return response.status, body

        try:
            yield request, tmp_path
        finally:
            server.shutdown()
            thread.join()


NOTE = "It does <u>not</u>\u2028exist"  # This separator also ends a line, for some readers.
FORM = {"decision-1": "reject", "note-1": NOTE, "decision-2": "accept"}


def test_review(pilot, site):
    request, folder = site
    (file,) = (folder / "runs").glob("*.jsonl")
    first, second = (address(row["run_id"]) for row in read_rows(file))
    status, index = request("GET", "/")
    assert status == 200 and "0 of 2 runs reviewed" in index and "To review" in index
    status, page = request("GET", first)
    assert status == 200 and "Ada &lt;i&gt;" in page
    assert "&lt;script&gt;" in page and "<script" not in page and "<b>quote" not in page
    assert "Not found" in page and "Not among the candidates" in page and "known proof" in page
    assert "What it missed" not in page and "does not cite" not in page

    assert request("POST", first, {"decision-1": "reject"})[0] == 409
    assert request("POST", first, FORM)[0] == 303
    decisions = read_rows(folder / "decisions.jsonl")
    assert [(d["decision"], d["note"]) for d in decisions] == [
        ("reject", NOTE),
        ("accept", ""),
    ]
    assert {(d["problem_id"], d["reviewer"], d["role"]) for d in decisions} == {
        ("math-001", "Ada <i>", "analyst")
    }
    page = request("GET", first)[1]
    assert "What it missed" in page and "&lt;u&gt;not" in page and "<u>" not in page
    assert "1 of 2 runs reviewed" in request("GET", "/")[1]

    # A colleague who clones the repository has the records, but not the checkpoints.
    (folder / "operations.sqlite3").unlink()
    Reviews(pilot, folder, "Ada <i>", "analyst")
    assert request("POST", first, FORM)[0] == 409
    assert request("POST", second, FORM)[0] == 303
    assert len(read_rows(folder / "decisions.jsonl")) == 4
    assert "Everything is reviewed" in request("GET", "/")[1]


def test_review_refuses_other_sites(site):
    request, folder = site
    (file,) = (folder / "runs").glob("*.jsonl")
    run_address = address(read_rows(file)[0]["run_id"])
    assert request("GET", "/", Host="evil.example")[0] == 403
    assert request("POST", run_address, FORM, Origin="http://evil.example")[0] == 403
    assert request("GET", "/run?id=unknown")[0] == 404
    assert not (folder / "decisions.jsonl").exists()


@pytest.fixture
def command(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(run, "RESULTS", tmp_path)
    monkeypatch.setattr(durable, "settings", lambda: settings(tmp_path / ".env"))

    def execute(*args):
        monkeypatch.setattr(sys, "argv", ["run", *args])
        run.main()
        return capsys.readouterr().out

    return execute


def test_run_without_a_model(command, tmp_path, capsys):
    assert "a placeholder answered" in command("--limit", "1")
    assert len(list((tmp_path / "placeholder/runs").glob("*.jsonl"))) == 2
    for args, message in [
        (["agent-with-decisions"], "no decision is recorded"),
        (["other"], "unknown approach other"),
        (["--limit", "0"], "must be positive"),
    ]:
        with pytest.raises(SystemExit):
            command(*args)
        assert message in capsys.readouterr().err


def test_the_strict_approaches_run_by_default(command, tmp_path):
    command("--limit", "1")
    files = (tmp_path / "placeholder/runs").iterdir()
    assert {read_rows(file)[0]["approach"] for file in files} == {"rerank-50", "strict-agent"}


def test_run_with_a_model_named_in_the_file(command, tmp_path):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers["Authorization"], body["model"]))
            reply = {**Placeholder().chat(**body), "usage": {"prompt_tokens": 1_000}}
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}/v1"
        (tmp_path / ".env").write_text(
            f"MODEL_BASE_URL={url}\nMODEL_API_KEY=secret\nAGENT_MODEL=team/model:9b\n"
        )
        try:
            printed = command("agent", "--limit", "2")
        finally:
            server.shutdown()
            thread.join()
    assert requests == [("/v1/chat/completions", "Bearer secret", "team/model:9b")] * 4
    assert "4,000 tokens read and 0 written for 2 theorems: about 100,000 and 0 for all" in printed
    assert "placeholder" not in printed and "| LLM agent, team/model:9b, " in printed
    (file,) = (tmp_path / "runs").iterdir()
    assert file.name.startswith("agent-team-model-9b-")
    assert "secret" not in printed + file.read_text(encoding="utf8")
    with Journal(tmp_path / "operations.sqlite3").transaction() as db:
        origins = json.loads(db.execute("select manifest from runs").fetchone()[0])["origins"]
    assert origins["provider"] == origins["model"] == ".env"


def test_plain_command_reuses_a_raw_reply(command, tmp_path, monkeypatch):
    monkeypatch.setattr(durable, "summary", lambda pilot, folder: "")
    model = Scripted({"submit": [suggestion("a")]})
    monkeypatch.setattr(durable, "connect", lambda chosen, timeout: (model, "m"))
    with (
        patch.object(durable, "interpret", side_effect=KeyboardInterrupt),
        pytest.raises(SystemExit) as stopped,
    ):
        command("agent", "--limit", "1")
    assert stopped.value.code == 130
    with Journal(tmp_path / "operations.sqlite3").transaction() as db:
        raw, output = db.execute(
            "select raw,output from operations where location='0/chat'"
        ).fetchone()
    assert json.loads(raw)["usage"]["prompt_tokens"] == 10
    assert output is None
    command("agent", "--limit", "1")
    (file,) = (tmp_path / "runs").glob("*.jsonl")
    rows = read_rows(file)
    assert rows[0]["suggestions"][0]["id"] == "a"
    file.unlink()
    command("agent", "--limit", "1")
    assert read_rows(file) == rows

    moved = tmp_path / "moved"
    moved.mkdir()
    shutil.copyfile(tmp_path / "operations.sqlite3", moved / "operations.sqlite3")
    monkeypatch.setattr(run, "RESULTS", moved)
    command("agent", "--limit", "1")
    assert read_rows(moved / "runs" / file.name) == rows
    assert len(model.seen) == 1


def test_review_and_learning_use_the_journal(pilot, command, tmp_path):
    command("rerank", "--limit", "3")
    folder = tmp_path / "placeholder"
    reviews = Reviews(pilot, folder, "Ada", "analyst")
    family = pilot.problems["math-001"]["family_id"]
    row = next(
        r for r in reviews.runs().values() if pilot.problems[r["problem_id"]]["family_id"] != family
    )
    form = {f"decision-{n}": ["accept"] for n in range(1, 11)}
    with pytest.raises(ValueError, match="Run mismatch"):
        reviews.save({**row, "problem_id": "math-002"}, form)
    reviews.save(row, form)
    with pytest.raises(ValueError, match="Already reviewed"):
        reviews.save(row, form)
    with reviews.journal.transaction() as db:
        assert db.execute("select count(*) from reviews").fetchone() == (1,)
    path = folder / "decisions.jsonl"
    decisions = read_rows(path)
    assert len(decisions) == 10
    path.unlink()
    command("agent-with-decisions", "--limit", "1")
    assert read_rows(path) == decisions
    (file,) = (folder / "runs").glob("agent-with-decisions-*.jsonl")
    series = Series("agent-with-decisions", "placeholder", tuple(decisions))
    assert file.name.startswith(series.label + "-")
    with reviews.journal.transaction() as db:
        (raw,) = db.execute(
            "select input from operations where run=? and location='0/chat'",
            (read_rows(file)[0]["run_id"],),
        ).fetchone()
    prompt = json.loads(json.loads(raw)[0]["messages"][1]["content"])
    assert prompt["reviewed_examples"] == reviewed_examples(pilot, "math-001", decisions)
    assert len(prompt["reviewed_examples"]) == 1


def test_published_runs_and_shared_decisions(pilot, command, tmp_path, monkeypatch):
    source = RESULTS / "runs/rerank-gpt-6-luna-dd07163c.jsonl"
    file = tmp_path / "runs" / source.name
    file.parent.mkdir()
    shutil.copyfile(source, file)
    before = file.stat().st_mtime_ns
    first, second, *_ = read_rows(file)
    shared = decide(first["problem_id"], first["suggestions"][0]["id"])
    shared["run_id"] = first["run_id"]
    path = tmp_path / "decisions.jsonl"
    append_rows(path, [shared])
    reviews = Reviews(pilot, tmp_path, "Ada", "analyst")
    assert reviews.runs()[second["run_id"]] == second
    form = {f"decision-{n}": ["reject"] for n, _ in enumerate(second["suggestions"], 1)}
    reviews.save(second, form)
    assert shared in read_rows(path)
    later = {**shared, "result_id": first["suggestions"][1]["id"]}
    append_rows(path, [later])
    assert later in saved_decisions(reviews.journal, tmp_path)
    path.unlink()
    model = Scripted({"submit": [suggestion("a")]})
    monkeypatch.setattr(durable, "connect", lambda chosen, timeout: (model, "m"))
    assert first["model"] in command("agent", "--limit", "1")
    assert shared in read_rows(path) and later in read_rows(path)
    assert len(read_rows(path)) == 2 + len(form)
    assert first["run_id"] in reviews.runs()
    assert len(reviews.runs()) == len(read_rows(source)) + 1
    assert file.stat().st_mtime_ns == before
    assert file.read_bytes() == source.read_bytes()


def test_manifest_origins(command, tmp_path, monkeypatch):
    monkeypatch.setattr(durable, "summary", lambda pilot, folder: "")
    monkeypatch.setenv("AGENT_MODEL", "from-environment")
    monkeypatch.setenv("MODEL_BASE_URL", "https://example.org/v1")
    monkeypatch.setenv("MODEL_API_KEY", "secret")
    model = Scripted(*[{"submit": [suggestion("a")]}] * 2)
    monkeypatch.setattr(ModelAPI, "chat", model.chat)
    command("agent", "--limit", "1")
    command(
        "agent",
        "--limit",
        "1",
        "--model",
        "from-environment",
        "--review",
        "manual",
        "--repetition",
        "1",
        "--dispute",
        "partial",
    )
    command("rerank", "--limit", "1", "--offline")
    configurations = set()
    with Journal(tmp_path / "operations.sqlite3").transaction() as db:
        manifests = [row[0] for row in db.execute("select manifest from runs order by rowid")]
    for manifest in manifests:
        assert "secret" not in manifest and "example.org" not in manifest
        data = json.loads(manifest)
        assert data["settings"].keys() == data["origins"].keys()
        assert set(data["origins"].values()) <= {"default", "environment", ".env", "cli"}
    for file in (tmp_path / "runs").glob("*.jsonl"):
        (row,) = read_rows(file)
        configurations.add(row["configuration"])
    assert len(configurations) == 2  # Their scores must not replace one another.
    default, explicit, offline = [json.loads(item)["origins"] for item in manifests]
    assert default["provider"] == explicit["provider"] == default["model"] == "environment"
    assert explicit["model"] == offline["simulation"] == "cli"
    for key in ("review", "repetition", "dispute"):
        assert default[key] == "default" and explicit[key] == "cli"

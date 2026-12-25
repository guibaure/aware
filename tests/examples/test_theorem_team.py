"""How the team pilot settles an objection, and what it exports."""

import json
import sys

import pytest

from aware.agents import ChildResult, join
from aware.config import resolve
from aware.decisions import decision_history
from aware.execution import (
    ExecutionManifest,
    Journal,
    OperationPendingError,
    OperationResult,
    UncertainOperationError,
)
from examples.math_results_pilot.pilot import DATA, load_pilot
from examples.theorem_agent import evaluate, rule, run
from examples.theorem_agent.agent import (
    OBJECTIVE,
    RULES,
    check,
    open_objections,
    qualify,
)
from examples.theorem_agent.durable import rule as settle_objection
from examples.theorem_agent.durable import team
from examples.theorem_agent.model import Placeholder

PROBLEM = "math-001"


@pytest.fixture(scope="module")
def pilot():
    return load_pilot(DATA)


class Team:
    """Plays every role: the critic objects to the first suggestion, and the arbiters disagree."""

    def __init__(self, lost=()):
        self.lost = set(lost)
        self.calls = []

    def __call__(self, op):
        self.calls.append(op.location)
        if op.location in self.lost:
            raise ConnectionError("The reply was lost")
        raw = Placeholder().chat(**op.inputs)
        if op.location == "critic":
            first = json.loads(op.inputs["messages"][1]["content"])["suggestions"][0]
            objection = {"id": first["id"], "reason": "Missing hypothesis", "evidence": "x"}
            raw = reply(json.dumps({"objections": [objection]}))
        elif op.location.startswith("arbiter"):
            raw = reply("The objection is unfounded.")
        return OperationResult(raw, {"total_tokens": 1})


def reply(text):
    return {"choices": [{"message": {"content": text}}]}


@pytest.fixture
def play(pilot, tmp_path):
    """Run the team, as each command would: with a new session on the saved journal."""

    def execute(model, *, retry=False, **options):
        dispute = options.pop("dispute", "partial")
        chosen = {"critic_model": "c", "arbiter": "model", "arbitration": 2, **options}
        settings, origins = resolve(chosen, {}, None)
        settings.update(simulation=False, dispute=dispute)
        journal = Journal(tmp_path / "db", RULES)
        session = journal.open("p", ExecutionManifest("team", settings, origins, OBJECTIVE))
        session.retry_pending = retry
        return session, lambda: team(pilot, PROBLEM, session, model)

    return execute


def test_agreements_do_not_dismiss_an_objection(play):
    model = Team()
    session, work = play(model)
    state = work()

    assert model.calls == ["ranker", "critic", "arbiter-0", "arbiter-1"]
    first, *others = qualify(state["suggestions"], session.observations())
    assert first["status"] == "disputed"
    assert {row["status"] for row in others} == {"accepted"}
    assert len(state["suggestions"]) == 10  # Qualified, not filtered.
    resolution = state["resolution"]
    assert resolution["advice"] == ["The objection is unfounded."] * 2
    assert [row["id"] for row in resolution["disputed"]] == [first["id"]]
    assert resolution["contradictions"] == list(first["objections"])
    assert decision_history(session)[-1].action == "deliver_partially"
    acceptance = session.complete(state)
    assert acceptance.verdict == "indeterminate"
    assert acceptance.criteria == {
        "candidates": "satisfied",
        "quotes": "satisfied",
        "objections": "indeterminate",
    }


def test_the_critic_and_the_ranker_reference_their_observations(play):
    session, work = play(Team())
    work()
    results = [join(session, name).children[0] for name in ("ranker", "critic")]
    assert all(isinstance(child, ChildResult) for child in results)
    assert [len(child.observations) for child in results] == [10, 1]
    observed = {item.identity: item for item in session.observations()}
    (objection,) = (observed[key] for key in results[1].observations)
    assert objection.assessment is None and objection.run == results[1].run_id


@pytest.mark.parametrize("agreements", [1, 2])
@pytest.mark.parametrize(
    ("dispute", "action"), [("partial", "deliver_partially"), ("wait", "wait")]
)
def test_a_lost_reply_and_a_small_budget_ask_for_no_other_call(play, dispute, action, agreements):
    """An objection, agreements, one call left, and another advice whose reply was lost."""
    lost = f"arbiter-{agreements}"
    options = {
        "dispute": dispute,
        "arbitration": agreements + 1,
        "max_model_calls": agreements + 4,
        "max_attempts": 1,
    }
    broken = Team(lost={lost})
    session, work = play(broken, **options)
    with pytest.raises(ConnectionError):
        work()

    silent = Team()
    session, work = play(silent, **options)
    if dispute == "wait":
        with pytest.raises(OperationPendingError, match="Missing hypothesis"):
            work()
    else:
        state = work()
        assert join(session, lost).children[0].status == "failed"
        assert state["resolution"]["advice"] == ["The objection is unfounded."] * agreements
        assert session.complete(state).criteria["objections"] == "indeterminate"
    assert silent.calls == []
    decision = decision_history(session)[-1]
    assert decision.action == action
    assert len(decision.context.uncertain) == 1
    assert len(open_objections(decision.context.observations)) == 1
    assert session.usage()["calls"] == agreements + 3 and session.usage()["unknown_usage"] == 1


def test_a_small_budget_refuses_the_arbiter(play):
    session, work = play(Team(), max_model_calls=2)
    state = work()
    assert "advice" not in state["resolution"]
    (decision,) = decision_history(session)
    assert decision.action == "deliver_partially"
    assert decision.refused == {"ask_arbiter": "budget"}


@pytest.mark.parametrize(
    ("ruling", "status", "verdict"),
    [("dismissed", "accepted", "satisfied"), ("upheld", "refused", "not_satisfied")],
)
def test_a_ruling_ends_the_wait(play, ruling, status, verdict):
    model = Team()
    session, work = play(model, dispute="wait", arbiter="off")
    with pytest.raises(OperationPendingError):
        work()
    (objection,) = open_objections(session.observations())
    with pytest.raises(ValueError, match="Unknown objection"):
        settle_objection(session, "another", ruling, "Checked by hand")
    settle_objection(session, objection.identity, ruling, "Checked by hand")

    session, work = play(model, dispute="wait", arbiter="off")
    state = work()
    assert model.calls == ["ranker", "critic"]
    assert [d.action for d in decision_history(session)] == ["wait", "deliver"]
    rows = qualify(state["suggestions"], session.observations())
    assert rows[0]["status"] == status
    assert session.complete(state).verdict == verdict


def test_a_retry_continues_after_a_wait(play):
    options = {"dispute": "wait", "arbitration": 1}
    session, work = play(Team(lost={"arbiter-0"}), **options)
    with pytest.raises(ConnectionError):
        work()
    session, work = play(Team(), **options)
    with pytest.raises(OperationPendingError):
        work()
    model = Team()
    session, work = play(model, retry=True, **options)
    with pytest.raises(OperationPendingError):
        work()
    assert model.calls == ["arbiter-0"]
    assert not decision_history(session)[-1].context.uncertain


def test_checks_refuse_a_suggestion_without_the_library(pilot):
    problem = pilot.problems[PROBLEM]
    twin = next(
        key
        for key, row in pilot.results.items()
        if row["source_id"] != problem["source_id"] and key not in problem["candidate_exclusions"]
    )
    quote = pilot.results[twin]["formal_type"].split()[0]
    theorem = problem["query"]["formal_statement"].split()[0]
    row = {"id": twin, "theorem_quote": theorem, "declaration_quote": quote}
    informative = {**row, "checks": check(pilot, PROBLEM, row)}
    assert not informative["checks"]["same_library"]
    invented = {**row, "id": "invented"}
    refused = {**invented, "checks": check(pilot, PROBLEM, invented)}
    assert [r["status"] for r in qualify([informative, refused], ())] == ["accepted", "refused"]


@pytest.fixture
def command(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr("examples.theorem_agent.durable.Placeholder.chat", chat)

    def execute(module, *arguments):
        monkeypatch.setattr(sys, "argv", ["command", *map(str, arguments)])
        module.main()
        return capsys.readouterr().out

    def exports():
        rows = [
            json.loads(line)
            for file in (tmp_path / "placeholder/runs").glob("*.jsonl")
            for line in file.read_text().splitlines()
        ]
        return {row["run_id"]: row for row in rows}

    return execute, exports, tmp_path


original = Placeholder.chat


def chat(self, model, messages, **options):
    given = json.loads(messages[-1]["content"])
    if given.get("role") != "critic":
        return original(self, model, messages, **options)
    first = given["suggestions"][0]["id"]
    objection = {"id": first, "reason": "Missing hypothesis", "evidence": "x"}
    return reply(json.dumps({"objections": [objection]}))


def test_exports_can_be_judged_again_and_replaced(command, monkeypatch):
    execute, exports, folder = command
    options = ("team", "--offline", "--limit", 1, "--review", "off", "--state-dir", folder)
    options = (*options, "--critic-model", "c")
    execute(run, *options)
    ((first, row),) = exports().items()
    assert row["replaces"] is None
    assert row["acceptance"]["verdict"] == "indeterminate"
    assert row["objective"]["identity"] == OBJECTIVE.identity
    assert [item["action"] for item in row["decisions"]] == ["deliver_partially"]
    known = {item["identity"] for item in row["observations"]}
    assert known.issuperset(row["decisions"][0]["context"]["observations"])
    assert len(row["suggestions"]) == len(row["qualifications"]) == 10

    monkeypatch.setattr("examples.theorem_agent.durable.Placeholder.chat", None)
    assert evaluate.acceptance(row).verdict == "indeterminate"
    assert json.loads(execute(evaluate, "--state-dir", folder))["acceptance"] == "indeterminate"
    monkeypatch.setattr("examples.theorem_agent.durable.Placeholder.chat", chat)

    # Another policy is another run, which keeps a link to the first one and shares its budget.
    series = first.partition(":")[0]
    replace = ("--after", series, "--reason", "Wait for a ruling")
    with pytest.raises(SystemExit, match="Missing hypothesis") as stopped:
        execute(run, *options, "--dispute", "wait", *replace)
    waiting = next(word for word in str(stopped.value).split() if word.startswith("team-"))
    objection = str(stopped.value).split("ruling:\n")[1].split()[0]
    execute(rule, folder, waiting, objection, "dismissed", "--reason", "Checked by hand")
    execute(run, *options, "--dispute", "wait")
    rows = exports()
    assert rows[first] == row
    second = rows[waiting]
    assert second["replaces"] == [first, "Wait for a ruling"]
    assert second["acceptance"]["verdict"] == "satisfied"
    assert second["decisions"][-1]["context"]["used"] == 4
    assert second["accounting"]["calls"] == 2


def test_an_uncertain_reply_still_stops_the_other_roles(play):
    session, work = play(Team(lost={"critic"}))
    with pytest.raises(ConnectionError):
        work()
    session, work = play(Team())
    with pytest.raises(UncertainOperationError):
        work()
    assert decision_history(session) == ()


def test_a_link_needs_the_series_that_it_replaces(command):
    execute, exports, folder = command
    options = ("team", "--offline", "--limit", 1, "--review", "off", "--state-dir", folder)
    with pytest.raises(SystemExit, match="No run belongs to team-typo"):
        execute(run, *options, "--after", "team-typo", "--reason", "Better")
    execute(run, *options, "--repetition", 1)
    execute(run, *options, "--repetition", 2)
    first, second = sorted(exports())
    # Both exist and neither replaced the other, so a link would rewrite their history.
    with pytest.raises(SystemExit, match="can't replace"):
        execute(
            run,
            *(*options, "--repetition", exports()[second]["repetition"]),
            *("--after", first.partition(":")[0], "--reason", "Better"),
        )
    assert {row["replaces"] for row in exports().values()} == {None}


def test_an_interrupted_ruling_can_be_repeated(play, monkeypatch):
    options = {"dispute": "wait", "arbiter": "off", "max_attempts": 1}
    session, work = play(Team(), **options)
    with pytest.raises(OperationPendingError):
        work()
    (objection,) = open_objections(session.observations())
    ruling = (objection.identity, "dismissed", "Checked by hand")
    with monkeypatch.context() as patch:
        patch.setattr(session, "observe", interrupt)
        with pytest.raises(KeyboardInterrupt):
            settle_objection(session, *ruling)
    session, work = play(Team(), **options)
    settle_objection(session, *ruling)
    assert session.complete(work()).verdict == "satisfied"


def interrupt(*arguments, **options):
    raise KeyboardInterrupt


def test_the_plain_run_exports_what_a_new_judgement_needs(pilot, tmp_path, monkeypatch):
    monkeypatch.setattr(run, "RESULTS", tmp_path)
    monkeypatch.setattr("examples.theorem_agent.durable.settings", lambda: {})
    monkeypatch.setattr(sys, "argv", ["run", "rerank-50", "--limit", "1"])
    run.main()
    (file,) = (tmp_path / "placeholder/runs").glob("*.jsonl")
    row = json.loads(file.read_text())
    assert evaluate.acceptance(row).verdict == row["acceptance"]["verdict"] == "satisfied"

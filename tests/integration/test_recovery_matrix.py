"""Interrupt real workflows at each durable boundary, then check that they resume."""

import json
import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event
from time import sleep

import pytest

from aware import ExecutionManifest, Journal, OperationResult
from aware.config import resolve
from aware.matching import CandidateBatch, MatchResult, PipelineOutcome, RerankResult, StageOutcome
from aware.matching.catalogue import SQLiteCatalogue
from aware.matching.contracts import ComponentRequirements
from aware.matching.execution import compile_matching_workflow
from aware.matching.lexical import lexical_pipeline
from aware.matching.model_api import ModelAPI, model_workflow
from aware.remote import command
from aware.runtime import WorkflowRunner
from aware.worker import work
from examples.math_results_pilot.pilot import DATA, load_pilot
from examples.theorem_agent import agent
from examples.theorem_agent.agent import Series
from examples.theorem_agent.durable import single, team
from examples.theorem_agent.model import Placeholder
from tests.objectives import OBJECTIVE, RULES


class Interrupted(BaseException):
    """Stands for a process that stops just after a commit."""


class InterruptedJournal(Journal):
    commits = 0
    stop_after = None

    @contextmanager
    def transaction(self):
        nested = getattr(self._local, "connection", None) is not None
        with super().transaction() as db:
            yield db
        if not nested:
            self.commits += 1
            if self.commits == self.stop_after:
                raise Interrupted


@pytest.mark.parametrize("approach", ["agent", "team", "disputed team"])
def test_every_commit_is_a_safe_place_to_stop(tmp_path, approach):
    pilot = load_pilot(DATA)
    options = {"arbiter": "model", "critic_model": "c", "researcher_model": "r"}
    settings, origins = resolve({**options, "supervisor": "audit"}, {}, None)
    settings["simulation"] = False
    manifest = ExecutionManifest(approach, settings, origins, agent.OBJECTIVE)

    def run(journal, calls):
        def execute(op):
            calls.append((op.run_id, op.location, op.attempt))
            raw = Placeholder().chat(**op.inputs)
            if approach == "disputed team" and op.location == "critic":
                first = json.loads(op.inputs["messages"][1]["content"])["suggestions"][0]["id"]
                objection = {"id": first, "reason": "Missing hypothesis", "evidence": "x"}
                raw["choices"][0]["message"]["content"] = json.dumps({"objections": [objection]})
            return OperationResult(raw, {"prompt_tokens": 1})

        session = journal.open("p", manifest)
        session.retry_pending = True
        output = (
            team(pilot, "math-001", session, execute)
            if approach != "agent"
            else single(pilot, "math-001", Series("agent", "placeholder"), session, execute)
        )
        session.complete(output, location="export")
        return output

    whole = InterruptedJournal(tmp_path / "whole", agent.RULES)
    expected = run(whole, [])
    assert whole.commits > 20
    assert ("advice" in expected.get("resolution", {})) == (approach == "disputed team")
    for cut in range(1, whole.commits):
        journal = InterruptedJournal(tmp_path / f"cut-{cut}", agent.RULES)
        journal.stop_after = cut
        before, after = [], []
        with pytest.raises(Interrupted):
            run(journal, before)
        with journal.transaction() as db:
            confirmed = {
                row[0] for row in db.execute("select id from attempts where raw is not null")
            }
            if db.execute("select 1 from operations where location='export'").fetchone():
                continue
        assert run(journal, after) == expected, cut
        kept = {call[:2] for call in before if call[2] in confirmed}
        assert kept.isdisjoint(call[:2] for call in after), cut


class FixedModel(ModelAPI):
    """Gives the same reply to the same request, including replies that cannot be read."""

    def _post(self, path, payload):
        self.calls.append(path)
        usage = {"total_tokens": 1}
        if path == "embeddings":
            data = [
                {"index": i, "embedding": [len(text), 1]} for i, text in enumerate(payload["input"])
            ]
            return {"data": data[:-1] if "no vector" in payload["input"] else data, "usage": usage}
        prompt = json.loads(payload["messages"][1]["content"])
        order = list(reversed(range(len(prompt["documents"]))))
        if prompt["query"] == "bad order":
            order = [99]
        return {
            "choices": [{"message": {"content": json.dumps({"order": order})}}],
            "usage": usage,
        }


class Choosy:
    requirements = ComponentRequirements()

    def match(self, query, catalogue, candidates):
        return MatchResult(CandidateBatch() if query.query_id == "refuse" else candidates)

    def rerank(self, query, catalogue, candidates):
        if query.query_id == "abstain":
            return RerankResult(outcome=StageOutcome.ABSTAINED)
        return RerankResult(candidates.identities[::-1], outcome=StageOutcome.COMPLETED)


@pytest.mark.parametrize(
    "outcomes",
    [
        {"bike": PipelineOutcome.COMPLETED, "nothing": PipelineOutcome.EMPTY_RETRIEVAL},
        {
            "refuse": PipelineOutcome.MATCH_REJECTED,
            "abstain": PipelineOutcome.RERANKER_ABSTAINED,
        },
        {
            "bad order": PipelineOutcome.EXECUTION_FAILED,
            "no vector": PipelineOutcome.EXECUTION_FAILED,
        },
    ],
    ids=lambda outcomes: "-".join(outcomes).replace(" ", "_"),
)
def test_matching_gives_the_same_results_wherever_it_stops(tmp_path, monkeypatch, outcomes):
    monkeypatch.setattr("time.perf_counter", lambda: 0.0)
    records = {"a": "bike", "b": "bicycle", "c": "soup"}
    hidden = {"nothing": list(records)} if "nothing" in outcomes else {}
    state = {"queries": list(outcomes), "excluded_by_id": hidden}
    manifest = ExecutionManifest("v1", *resolve({"max_steps": 100}, {}, None), OBJECTIVE)

    def workflow(folder):
        client = FixedModel("http://localhost/v1", "")
        object.__setattr__(client, "calls", [])
        words = {"tokenize": str.split, "tokenizer_id": "split", "query_id": str}
        initial = lexical_pipeline(query_text=str, method="idf_cosine", top_k=2, **words)
        initial.matcher = initial.reranker = Choosy()
        folder.mkdir()
        flow = model_workflow(
            client,
            embedding_model="embed",
            ranking_model="rank",
            store=SQLiteCatalogue(folder / "vectors"),
            cache_queries=False,
            batch_size=2,
            initial=initial,
        )
        return flow, client.calls

    def resume(journal, flow):
        bindings = {"catalogue": records, "catalogue_revision": "1", "external_effect": False}
        definition, tools, codec = compile_matching_workflow(flow, bindings, manifest)
        session = journal.open("job", manifest)
        session.retry_pending = True
        runner = WorkflowRunner(tools, definition=definition, codec=codec, session=session)
        with journal.transaction() as db:
            started = db.execute("select 1 from checkpoints").fetchone()
        result = runner.resume("job") if started else runner.start(state)
        assert result.status == "completed", result.error
        return result.state["results"], session.usage()

    flow, calls = workflow(tmp_path / "direct")
    direct = flow.run_batch(records, **state)
    assert [result.outcome for result in direct] == list(outcomes.values())
    flow, durable = workflow(tmp_path / "whole")
    whole = InterruptedJournal(tmp_path / "whole" / "db", RULES)
    results, usage = resume(whole, flow)
    assert tuple(results) == direct and durable == calls
    # Even an unreadable reply keeps its usage.
    assert usage == {
        "calls": len(calls),
        "unknown_usage": 0,
        "usage": {"total_tokens": len(calls)},
    }
    for cut in range(1, whole.commits):
        flow, seen = workflow(tmp_path / f"cut-{cut}")
        journal = InterruptedJournal(tmp_path / f"cut-{cut}" / "db", RULES)
        journal.stop_after = cut
        with pytest.raises(Interrupted):
            resume(journal, flow)
        results, _ = resume(journal, flow)
        assert tuple(results) == direct, cut
        assert sorted(seen) == sorted(calls), cut


COORDINATOR = """
import sys, time
from pathlib import Path
from aware import Journal
from aware.control import Workflow
from tests.objectives import OBJECTIVE, RULES
from aware.service import coordinator

def flow(session, inputs, execute):
    slow = execute.using("slow-v1")
    return session.perform("ask", inputs, slow, lambda raw: raw["x"], model=True)

with coordinator(None, 60, 1, "w" * 32, ("127.0.0.1", int(sys.argv[2])),
                 journal=Journal(Path(sys.argv[1]), RULES), client_token="c" * 32,
                 workflows={"ask-v1": Workflow(OBJECTIVE, flow)}):
    print("ready", flush=True)
    time.sleep(60)
"""


def test_a_killed_coordinator_still_receives_the_reply(tmp_path, monkeypatch):
    monkeypatch.setenv("AWARE_CLIENT_TOKEN", "c" * 32)
    monkeypatch.setattr("aware.worker.RECONNECT", (0.1,) * 200)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    started, release, calls = Event(), Event(), []

    def slow(x):
        calls.append(x)
        started.set()
        assert release.wait(30)
        return {"x": x * 2}

    def coordinator():
        process = subprocess.Popen(
            [sys.executable, "-c", COORDINATOR, str(tmp_path / "db"), str(port)],
            stdout=subprocess.PIPE,
            text=True,
        )
        assert process.stdout.readline() == "ready\n"
        return process

    process = coordinator()
    try:
        with ThreadPoolExecutor(1) as pool:
            command(None, port, "/start", {"run": "r", "definition": "ask-v1", "input": {"x": 21}})
            worker = pool.submit(work, port, "w" * 32, None, once=True, registry={"slow-v1": slow})
            assert started.wait(10)
            process.kill()
            process.wait()
            process.stdout.close()
            release.set()
            process = coordinator()
            worker.result(30)
        state = command(None, port, "/status", {"run": "r"})
        assert state["status"] == "interrupted"
        command(None, port, "/resume", {"run": "r", "revision": state["revision"]})
        for _ in range(200):
            state = command(None, port, "/status", {"run": "r"})
            if state["status"] != "running":
                break
            sleep(0.05)
        assert (state["status"], state["output"]) == ("completed", 42)
        assert calls == [21]
    finally:
        process.kill()
        process.wait()
        process.stdout.close()


def test_two_owners_cannot_reserve_the_same_balance(tmp_path):
    from aware.agents import BudgetGrant, DelegationSpec, delegate

    journal = Journal(tmp_path / "db", RULES)
    manifest = ExecutionManifest("v1", *resolve({"max_model_calls": 2}, {}, None), OBJECTIVE)
    revision = journal.open("p", manifest).revision
    specs = (DelegationSpec("t", {}, ("model",), BudgetGrant(2), OBJECTIVE),)

    def reserve(group):
        session = journal.open("p", manifest)
        assert session.revision >= revision
        try:
            return delegate(session, group, specs)
        except RuntimeError as error:
            return str(error)

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(reserve, ("a", "b")))
    # The loser either lost its ownership or found nothing left to reserve.
    assert sum(isinstance(result, tuple) for result in results) == 1
    assert {r for r in results if isinstance(r, str)} <= {"Stale owner", "Insufficient grant"}
    with journal.transaction() as db:
        assert db.execute("select sum(grant_calls) from links").fetchone() == (2,)


def test_an_invalid_reply_is_replaced_only_on_request(tmp_path):
    journal = Journal(tmp_path / "db", RULES)
    manifest = ExecutionManifest("v1", *resolve({"max_attempts": 2}, {}, None), OBJECTIVE)
    replies = iter(["not JSON", '{"x": 1}'])
    calls = []

    def execute(op):
        calls.append(op.attempt)
        return OperationResult(next(replies), {"tokens": 5})

    def ask(**options):
        return journal.open("p", manifest).perform(
            "ask", {}, execute, json.loads, model=True, **options
        )

    for _ in range(2):
        with pytest.raises(json.JSONDecodeError):
            ask()
    assert len(calls) == 1
    assert ask(retry=True) == ask() == {"x": 1}
    assert len(calls) == 2
    assert journal.open("p", manifest).usage() == {
        "calls": 2,
        "unknown_usage": 0,
        "usage": {"tokens": 10},
    }


@pytest.mark.parametrize("malformed", [{}, {"choices": []}, {"choices": [{"message": None}]}])
def test_the_agent_can_replace_a_malformed_reply(tmp_path, malformed):
    pilot = load_pilot(DATA)
    settings, origins = resolve({}, {}, None)
    settings["simulation"] = False
    journal = Journal(tmp_path / "db", RULES)
    replies = [malformed]

    def execute(op):
        return OperationResult(
            replies.pop() if replies else Placeholder().chat(**op.inputs), {"prompt_tokens": 1}
        )

    def run(retry):
        session = journal.open("p", ExecutionManifest("agent", settings, origins, OBJECTIVE))
        session.retry_pending = retry
        return single(pilot, "math-001", Series("agent", "placeholder"), session, execute)

    for _ in range(2):
        with pytest.raises(ValueError, match="Malformed chat reply"):
            run(retry=False)
    assert run(retry=True)["suggestions"]

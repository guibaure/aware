import pytest

from aware import ExecutionManifest, Journal, MatchingWorkflow, WorkflowRunner
from aware.config import resolve
from aware.matching import Candidate, CandidateBatch
from aware.matching.execution import compile_matching_workflow


def test_independent_matching_recovery(tmp_path):
    calls = []

    def first(ctx):
        calls.append(("first", ctx.query_id))
        return CandidateBatch(
            tuple(Candidate(k, scores={"a": 1}, evidence=({"proof": [k]},)) for k in ctx.catalogue)
        )

    def second(ctx):
        calls.append(("second", ctx.query_id))
        if len(calls) == 4:
            raise KeyboardInterrupt
        return ctx.current

    flow = MatchingWorkflow(query_id=str, stages={"first": first, "second": second})
    records = {"a": "apple", "p": "pear"}
    state = {"queries": ["1", "2"], "excluded_by_id": {"2": ["a"]}}
    spec = ExecutionManifest("fruit-v1", *resolve({}, {}, tmp_path / "none"))
    definition, tools, codec = compile_matching_workflow(
        flow, {"catalogue": records, "catalogue_revision": "1", "external_effect": False}, spec
    )
    journal = Journal(tmp_path / "db")

    def runner():
        return WorkflowRunner(
            tools, definition=definition, codec=codec, session=journal.open("job", spec)
        )

    with pytest.raises(KeyboardInterrupt):
        runner().start(state)
    result = runner().resume("job")
    assert result.status == "completed"
    assert calls == [
        ("first", "1"),
        ("second", "1"),
        ("first", "2"),
        ("second", "2"),
        ("second", "2"),
    ]
    assert result.state["results"][1].candidates.identities == ("p",)
    assert result.state["results"][1].candidates.candidates[0].evidence[0]["proof"] == ["p"]
    with journal.transaction() as con:
        names = [
            row[0] for row in con.execute("select location from events where kind='checkpoint'")
        ]
    assert sum(name.endswith("/catalogue") for name in names) == 2


def test_lexical_preparation_once_per_view(tmp_path):
    calls = []

    def text(record):
        calls.append(record)
        return record

    flow = MatchingWorkflow.lexical(record_text=text)
    spec = ExecutionManifest("v1", *resolve({}, {}, tmp_path / "none"))
    definition, tools, codec = compile_matching_workflow(
        flow,
        {
            "catalogue": {"p": "pear", "a": "apple"},
            "catalogue_revision": "1",
            "external_effect": False,
        },
        spec,
    )
    journal = Journal(tmp_path / "db")
    state = {"queries": ["pear", "apple"]}
    result = WorkflowRunner(
        tools, definition=definition, codec=codec, session=journal.open("j", spec)
    ).start(state)
    assert result.status == "completed"
    assert calls == ["pear", "apple"]
    assert [r.candidates.identities[0] for r in result.state["results"]] == ["p", "a"]

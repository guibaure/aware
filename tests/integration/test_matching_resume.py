from dataclasses import replace

import pytest

from aware import ExecutionManifest, Journal, MatchingWorkflow, WorkflowRunner
from aware.config import resolve
from aware.matching import Candidate, CandidateBatch
from aware.matching.execution import compile_matching_workflow
from tests.objectives import OBJECTIVE, RULES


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
    spec = ExecutionManifest("fruit-v1", *resolve({}, {}, tmp_path / "none"), OBJECTIVE)
    definition, tools, codec = compile_matching_workflow(
        flow, {"catalogue": records, "catalogue_revision": "1", "external_effect": False}, spec
    )
    journal = Journal(tmp_path / "db", RULES)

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
    spec = ExecutionManifest("v1", *resolve({}, {}, tmp_path / "none"), OBJECTIVE)
    definition, tools, codec = compile_matching_workflow(
        flow,
        {
            "catalogue": {"p": "pear", "a": "apple"},
            "catalogue_revision": "1",
            "external_effect": False,
        },
        spec,
    )
    journal = Journal(tmp_path / "db", RULES)
    state = {"queries": ["pear", "apple"]}
    result = WorkflowRunner(
        tools, definition=definition, codec=codec, session=journal.open("j", spec)
    ).start(state)
    assert result.status == "completed"
    assert calls == ["pear", "apple"]
    assert [r.candidates.identities[0] for r in result.state["results"]] == ["p", "a"]


def filters(verdicts):
    from aware.matching import Decision, FilterResult, filter_stage

    def rule(name):
        return filter_stage(
            lambda ctx: FilterResult(
                tuple(
                    Decision(k, verdicts.get((name, k), "retained"), name, "checked", (k,))
                    for k in ctx.current.identities
                )
            ),
            indeterminate="pause",
        )

    return MatchingWorkflow(
        query_id=str,
        stages={
            "all": lambda ctx: CandidateBatch(tuple(map(Candidate, ctx.catalogue))),
            "first": rule("first"),
            "second": rule("second"),
            "reverse": lambda ctx: CandidateBatch(ctx.current.candidates[::-1]),
        },
    )


def durable(flow, tmp_path):
    spec = ExecutionManifest("v1", *resolve({}, {}, None), OBJECTIVE)
    definition, tools, codec = compile_matching_workflow(
        flow,
        {
            "catalogue": {"a": "x", "b": "xx", "c": "xxx"},
            "catalogue_revision": "1",
            "external_effect": False,
        },
        spec,
    )
    session = Journal(tmp_path / "db", RULES).open("job", spec)
    return WorkflowRunner(tools, definition=definition, codec=codec, session=session)


def test_every_filter_decision_survives_the_next_stages(tmp_path):
    flow = filters({("first", "a"): "excluded", ("second", "b"): "excluded"})
    direct = flow.run({"a": "x", "b": "xx", "c": "xxx"}, "q").candidates
    saved = durable(flow, tmp_path).start({"queries": ["q"]}).state["results"][0].candidates
    for batch in (direct, saved):
        assert batch.identities == ("c",)
        assert [(d.rule, d.identity, d.verdict) for d in batch.decisions] == [
            ("first", "a", "excluded"),
            ("first", "b", "retained"),
            ("first", "c", "retained"),
            ("second", "b", "excluded"),
            ("second", "c", "retained"),
        ]


def test_an_undecided_candidate_pauses_until_someone_decides(tmp_path):
    verdicts = {("second", "b"): "indeterminate"}
    flow = filters(verdicts)
    paused = durable(flow, tmp_path).start({"queries": ["q"]})
    assert paused.status == "failed" and "Decision required by second: second: b" in paused.error
    verdicts["second", "b"] = "excluded"
    result = durable(flow, tmp_path).resume("job", resolution="retry")
    assert result.status == "completed"
    assert result.state["results"][0].candidates.identities == ("c", "a")


def test_a_filled_cache_does_not_change_the_requests_of_a_resumed_run(tmp_path, monkeypatch):
    from aware.matching.catalogue import SQLiteCatalogue
    from aware.matching.model_api import semantic_stage

    requests = []

    def embed(chunk):
        requests.append(chunk)
        return [[len(text), 1] for text in chunk]

    store = SQLiteCatalogue(tmp_path / "vectors")
    semantic = semantic_stage(embed, top_k=2, store=store, cache_queries=False, space="s")
    flow = MatchingWorkflow(query_id=str, stages={"semantic": semantic})
    save = store.save_vectors

    def stop(space, vectors):
        save(space, vectors)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        # The stage is a closure over this store.
        patch.setattr(SQLiteCatalogue, "save_vectors", lambda self, *args: stop(*args))
        with pytest.raises(KeyboardInterrupt):
            durable(flow, tmp_path).start({"queries": ["q"]})
    runner = durable(flow, tmp_path)
    store.clear_vectors()
    save("s", {"x": [0.0, 1.0]})
    result = runner.resume("job")
    assert result.status == "completed", result.error
    assert result.state["results"][0].candidates.identities == ("a", "b")
    assert requests == [["q", "x", "xx", "xxx"]]


def test_a_run_pauses_if_the_cache_lost_the_vectors_that_it_used(tmp_path):
    from aware.matching.catalogue import SQLiteCatalogue
    from aware.matching.model_api import semantic_stage

    store = SQLiteCatalogue(tmp_path / "vectors")
    store.save_vectors("s", {"x": [0.0, 1.0]})
    replies = [KeyboardInterrupt, [[1, 1], [2, 1], [3, 1]]]

    def embed(chunk):
        reply = replies.pop(0)
        if reply is KeyboardInterrupt:
            raise reply
        return reply

    semantic = semantic_stage(embed, top_k=2, store=store, cache_queries=False, space="s")
    flow = MatchingWorkflow(query_id=str, stages={"semantic": semantic})
    with pytest.raises(KeyboardInterrupt):
        durable(flow, tmp_path).start({"queries": ["q"]})
    store.clear_vectors()
    paused = durable(flow, tmp_path).resume("job")
    assert paused.status == "failed" and "cache lost vectors" in paused.error
    store.save_vectors("s", {"x": [0.0, 1.0]})
    assert durable(flow, tmp_path).resume("job", resolution="retry").status == "completed"


def test_a_repeated_filter_keeps_its_log_wherever_the_run_stops(tmp_path):
    from aware.matching import Decision, FilterResult, filter_stage

    def decide(ctx):
        return FilterResult(
            tuple(Decision(k, "retained", "rule", "checked", ()) for k in ctx.current.identities)
        )

    interruptions = [KeyboardInterrupt]

    def earlier(ctx):
        if interruptions:
            raise interruptions.pop()
        return ctx.outputs["first"]

    keep = filter_stage(decide, indeterminate="exclude")
    stages = {
        "all": lambda ctx: CandidateBatch(tuple(map(Candidate, ctx.catalogue))),
        "first": keep,
        "second": keep,
        "earlier": earlier,
    }
    flow = MatchingWorkflow(query_id=str, stages=stages)
    with pytest.raises(KeyboardInterrupt):
        durable(flow, tmp_path).start({"queries": ["q"]})
    resumed = durable(flow, tmp_path).resume("job").state["results"][0].candidates
    direct = flow.run({"a": "x", "b": "xx", "c": "xxx"}, "q").candidates
    for batch in (direct, resumed):
        assert [d.identity for d in batch.decisions] == ["a", "b", "c", "a", "b", "c"]


RECORDS = {"p": "pear", "a": "apple", "f": "fig"}


def lexical_run(tmp_path, record_text, *, model_stages=(), stages=None, records=RECORDS):
    """Return a function that starts a run on batches, one step for each."""
    flow = MatchingWorkflow.lexical(record_text=record_text)
    for name, stage in (stages or {}).items():
        flow = flow.then(name, stage)
    spec = ExecutionManifest("v1", *resolve({}, {}, None), OBJECTIVE)
    bindings = {
        "catalogue": records,
        "catalogue_revision": "1",
        "external_effect": False,
        "model_stages": model_stages,
    }
    _, tools, codec = compile_matching_workflow(flow, bindings, spec)
    journal = Journal(tmp_path / "db", RULES)

    def run(key, *batches):
        session = journal.open(key, spec)
        states = [
            tools["match"].durable(codec.decode(codec.encode(batch)), str(i), session)
            for i, batch in enumerate(batches)
        ]
        return session, [
            [result.candidates.identities for result in state["results"]] for state in states
        ]

    return run


def test_a_preparation_is_saved_once_by_catalogue_batch_and_view(tmp_path):
    prepared = []

    def text(record):
        prepared.append(record)
        return record

    run = lexical_run(tmp_path, text)
    fruit = {"queries": ["pear", "fig"]}
    hidden = {"queries": ["fig"], "excluded_by_id": {"fig": ["p"]}}
    _, first = run("first", fruit, fruit, {"queries": ["apple"]})
    assert first == [[("p",), ("f",)], [("p",), ("f",)], [("a",)]]
    assert prepared == ["pear", "apple", "fig"]
    # Another run of the same workflow reuses the catalogue. A new view needs its own.
    session, second = run("second", fruit, hidden)
    assert second == [[("p",), ("f",)], [("f",)]]
    assert prepared == ["pear", "apple", "fig", "apple", "fig"]
    with session.journal.transaction() as db:
        shared = db.execute("select path from matching_steps where run=''").fetchall()
        runs = db.execute("select run from matching_steps where path like '%/catalogue'").fetchall()
    # Two views of the catalogue, and three batches.
    assert len(shared) == 5
    assert sorted(run for (run,) in runs) == ["first"] * 3 + ["second"] * 2


def test_a_preparation_that_asked_a_model_stays_in_its_run(tmp_path):
    from aware.matching.transitions import model_call

    asked = []

    def describe(record):
        def ask():
            asked.append(record)
            return record

        return model_call("describe-" + record, record, ask)

    run = lexical_run(tmp_path, describe)
    fruit = {"queries": ["pear"]}
    session, _ = run("first", fruit, fruit)
    assert asked == ["pear", "apple", "fig"]
    session.complete(None)
    session.rerun("again")
    again, _ = run("again", fruit)
    assert asked == ["pear", "apple", "fig"] * 2
    assert session.usage()["calls"] == again.usage()["calls"] == 3


def test_another_catalogue_with_the_same_revision_shares_nothing(tmp_path):
    for key, records in ("first", {"x": "apple"}), ("second", {"x": "pear"}):
        _, (results,) = lexical_run(tmp_path, str, records=records)(key, {"queries": ["apple"]})
        assert results == [("x",) if key == "first" else ()]


def test_a_batch_prepared_from_the_reply_of_a_model_is_not_shared(tmp_path, monkeypatch):
    from aware.matching.preparation import BuilderPreparation
    from aware.matching.transitions import model_call

    prepare_catalogue = BuilderPreparation.prepare_catalogue
    prepare_batch = BuilderPreparation.prepare_batch
    replies = iter(["apple", "pear"])

    def translate(self, catalogue, requirements):
        context = prepare_catalogue(self, catalogue, requirements)
        word = model_call("translate", {}, lambda: next(replies))
        return replace(context, records={**context.records, "word": word})

    def rewrite(self, queries, catalogue, requirements):
        contexts = prepare_batch(self, queries, catalogue, requirements)
        return tuple(replace(item, source=catalogue.records["word"]) for item in contexts)

    monkeypatch.setattr(BuilderPreparation, "prepare_catalogue", translate)
    monkeypatch.setattr(BuilderPreparation, "prepare_batch", rewrite)
    run = lexical_run(tmp_path, str)
    for key, found in ("first", "a"), ("second", "p"):
        _, (results,) = run(key, {"queries": ["any"]})
        assert results == [(found,)]


def test_an_opaque_catalogue_stays_in_its_run(tmp_path):
    from aware.matching.transitions import Scope, checkpoint, recording

    journal, prepared = Journal(tmp_path / "db", RULES), []
    spec = ExecutionManifest("v1", *resolve({}, {}, None), OBJECTIVE)
    for key in "first", "first", "second":
        with recording(Scope(journal.open(key, spec), "match/0", "inputs", (), "flow", "match/0")):
            checkpoint("catalogue", lambda k=key: prepared.append(k), shared=object)
    assert prepared == ["first", "second"]


@pytest.mark.parametrize("opaque", [True, False])
def test_an_opaque_stage_is_one_call(tmp_path, opaque):
    from aware.matching.transitions import model_call

    sent = []

    def ask():
        sent.append("request")
        return "reply"

    def rank(ctx):
        model_call("rank", {}, ask)
        return ctx.current

    stages = {"ranker": rank}
    run = lexical_run(tmp_path, str, stages=stages, model_stages=("ranker",) if opaque else ())
    session, _ = run("job", {"queries": ["pear"]})
    assert sent == ["request"]
    assert session.usage()["calls"] == session.context().used == 1


@pytest.mark.parametrize(
    ("rows", "error"),
    [
        ([("a", "retained"), ("b", "retained")], "Incomplete"),
        ([("a", "retained"), ("b", "retained"), ("unknown", "retained")], "Incomplete"),
        ([("a", "retained"), ("b", "retained"), ("b", "retained")], "Incomplete"),
        ([("b", "retained"), ("a", "retained"), ("c", "retained")], "reordered"),
        ([("a", "retained"), ("b", "retained"), ("c", "dropped")], "Invalid decision"),
        ([("a", "retained"), ("b", "retained"), ("c", "excluded")], "Nothing supports"),
    ],
)
def test_a_filter_accounts_for_every_candidate(rows, error):
    from aware.matching import Decision, FilterResult

    batch = CandidateBatch(tuple(map(Candidate, "abc")))
    log = FilterResult(tuple(Decision(key, verdict, "rule", "read") for key, verdict in rows))
    with pytest.raises(ValueError, match=error):
        log.apply(batch, indeterminate="retain")


@pytest.mark.parametrize("evidence", ["text", ("",), (1,)])
def test_evidence_must_be_references(evidence):
    from aware.matching import Decision, FilterResult

    log = FilterResult((Decision("a", "excluded", "rule", "read", evidence),))
    with pytest.raises(ValueError, match="Invalid evidence"):
        log.apply(CandidateBatch((Candidate("a"),)), indeterminate="retain")


@pytest.mark.parametrize(("policy", "kept"), [("retain", ("a", "c")), ("exclude", ("a",))])
def test_a_filter_keeps_why_it_excluded_or_doubted_a_candidate(policy, kept):
    from aware.matching import Decision, FilterResult

    decisions = (
        Decision("a", "retained", "same-part", "same reference", ("extraction:1",)),
        Decision("b", "excluded", "same-part", "another reference", ("extraction:2",)),
        Decision("c", "indeterminate", "same-part", "nothing was extracted"),
    )
    batch = CandidateBatch(tuple(map(Candidate, "abc")))
    result = FilterResult(decisions).apply(batch, indeterminate=policy)
    assert result.identities == kept
    assert result.decisions == decisions

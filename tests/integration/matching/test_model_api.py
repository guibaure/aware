import json
import re
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread

import pytest

from aware import ExecutionManifest, Journal
from aware.config import resolve
from aware.matching import MatchingWorkflow, PipelineOutcome
from aware.matching.execution import compile_matching_workflow
from aware.matching.lexical import lexical_pipeline
from aware.matching.model_api import ModelAPI, model_workflow, semantic_stage
from tests.objectives import OBJECTIVE, RULES


@pytest.fixture
def endpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("AWARE_EMBEDDING_CACHE", str(tmp_path / "default.sqlite3"))
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers.get("Authorization"), body))
            if body["model"] == "error":
                self.send_error(429)
                return
            if self.path == "/v1/embeddings":
                data = {
                    "data": [
                        {"index": i, "embedding": [0, 1] if text == "soup" else [1, 0]}
                        for i, text in reversed(list(enumerate(body["input"])))
                    ]
                }
            else:
                reply = [1, 0] if body["model"] == "rank" else [0, 0]
                data = {"choices": [{"message": {"content": json.dumps({"order": reply})}}]}
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(data).encode())

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            yield ModelAPI(f"http://127.0.0.1:{server.server_port}/v1", "dummy"), requests
        finally:
            server.shutdown()
            thread.join()


def test_http_chain(endpoint):
    client, calls = endpoint
    flow = model_workflow(
        client,
        embedding_model="embed",
        ranking_model="rank",
        cache_queries=False,
        pool_size=1,
        batch_size=2,
    )
    result = flow.run(
        {"b": "bike", "a": "bicycle", "c": "soup", "private": "hidden"},
        "bike",
        excluded=["private"],
    )
    assert result.candidates.identities == ("b", "a")
    assert [path for path, _, _ in calls] == ["/v1/embeddings"] * 2 + ["/v1/chat/completions"]
    assert all(auth == "Bearer dummy" for _, auth, _ in calls)
    assert [body["input"] for _, _, body in calls[:-1]] == [["bike", "bike"], ["bicycle", "soup"]]
    prompt = json.loads(calls[-1][2]["messages"][1]["content"])
    assert prompt == {"query": "bike", "documents": ["bicycle", "bike"]}
    assert "dummy" not in repr(client)
    assert not flow.run({}, "empty").candidates.identities
    assert len(calls) == 3


@pytest.mark.parametrize("model,stage,n", [("error", "semantic", 1), ("bad", "model", 2)])
def test_stop_on_failure(endpoint, model, stage, n):
    client, calls = endpoint
    flow = model_workflow(client, embedding_model=model, ranking_model=model)
    result = flow.run({"a": "bike", "b": "cycle"}, "bike")
    assert result.outcome == PipelineOutcome.EXECUTION_FAILED
    assert stage in result.error and len(calls) == n


def test_chat(endpoint):
    client, calls = endpoint
    messages = [{"role": "user", "content": "Order these."}]
    response = client.chat("rank", messages, max_completion_tokens=100)
    assert response["choices"][0]["message"]["content"] == '{"order": [1, 0]}'
    sent = {"model": "rank", "messages": messages, "max_completion_tokens": 100}
    assert calls == [("/v1/chat/completions", "Bearer dummy", sent)]
    with pytest.raises(RuntimeError, match=r"(?s)HTTP 429: .*Too Many Requests") as error:
        client.chat("error", messages)
    assert "dummy" not in str(error.value)


def test_a_long_error_page_is_closed(endpoint, monkeypatch):
    client, _ = endpoint
    monkeypatch.setattr(BaseHTTPRequestHandler, "error_message_format", "Slow down. " * 100)
    getresponse, responses = HTTPConnection.getresponse, []

    def recorded(connection):
        responses.append(getresponse(connection))
        return responses[-1]

    monkeypatch.setattr(HTTPConnection, "getresponse", recorded)
    with pytest.raises(RuntimeError, match="HTTP 429: Slow down"):
        client.chat("error", [])
    assert responses[0].isclosed()


@pytest.mark.parametrize("vectors", [[], [[1], [1, 2]], [[0], [1]], [[1], [float("inf")]]])
def test_bad_vectors(vectors):
    flow = MatchingWorkflow(
        query_id=str, stages={"semantic": semantic_stage(lambda chunk: vectors, top_k=1)}
    )
    assert flow.run({"a": "bike"}, "bike").outcome == PipelineOutcome.EXECUTION_FAILED


def test_reject_insecure_transport():
    with pytest.raises(ValueError):
        ModelAPI("http://example.org/v1", "dummy")


def test_persistent_hybrid(endpoint, tmp_path):
    from aware.matching.catalogue import SQLiteCatalogue

    client, calls = endpoint
    path = tmp_path / "catalogue.sqlite3"
    store = SQLiteCatalogue(path)
    store.upsert(
        {"a": "bike", "b": "bike", "c": "soup", "d": "hidden"}, metadata={"a": {"year": 2024}}
    )

    def search(revision="1"):
        reopened = SQLiteCatalogue(path)
        flow = model_workflow(
            client, embedding_model="embed", store=reopened, cache_queries=False, revision=revision
        )
        result = flow.run(reopened.documents(), "ride", excluded=["d"])
        assert result.outcome == PipelineOutcome.COMPLETED
        return result.candidates.identities

    first = search()
    assert search() == first
    assert len(calls) == 2
    assert calls[0][2]["input"] == ["ride", "bike", "soup"]
    assert calls[1][2]["input"] == ["ride"]
    assert store.metadata("a") == {"year": 2024}
    store.upsert({"c": "cycle"})
    search()
    assert calls[-1][2]["input"] == ["ride", "cycle"]
    search("2")
    assert calls[-1][2]["input"] == ["ride", "bike", "cycle"]
    store.clear_vectors()
    search()
    assert calls[-1][2]["input"] == ["ride", "bike", "cycle"]


def test_cache_no_partial_write(tmp_path):
    from aware.matching.catalogue import SQLiteCatalogue

    store = SQLiteCatalogue(tmp_path / "db")

    def embed(chunk):
        return [[1], [1, 0]]

    flow = MatchingWorkflow(
        query_id=str, stages={"semantic": semantic_stage(embed, top_k=1, store=store, space="test")}
    )
    assert flow.run({"a": "text"}, "q").outcome == PipelineOutcome.EXECUTION_FAILED
    assert not store.vectors("test", ["q", "text"])
    with pytest.raises(ValueError):
        store.upsert({"a": "one", "b": ""})
    assert store.documents() == {}


def test_cache_first_by_default(endpoint):
    client, calls = endpoint

    def run(model="one", query="bike", **opts):
        flow = model_workflow(client, embedding_model=model, **opts)
        result = flow.run({"a": "bike", "b": "cycle"}, query)
        assert result.outcome == PipelineOutcome.COMPLETED
        return result.candidates

    assert run() == run()
    assert len(calls) == 1 and calls[0][2]["input"] == ["bike", "cycle"]
    run(query="new")
    assert calls[-1][2]["input"] == ["new"]
    run(model="two")
    assert calls[-1][2]["input"] == ["bike", "cycle"]
    run(cache=False)
    assert len(calls) == 4


GUIDES = {
    "a": {"title": "bike", "language": "en", "owner": "private"},
    "b": {"title": "cycle", "language": "en", "owner": "private"},
    "c": {"title": "bike", "language": "fr", "owner": "private"},
}


def test_hybrid_search_over_records_that_are_not_texts(endpoint):
    client, calls = endpoint
    flow = model_workflow(
        client,
        embedding_model="embed",
        ranking_model="rank",
        query_id=lambda q: q["id"],
        query_text=lambda q: q["text"],
        record_text=lambda guide: guide["title"],
        eligible=lambda q, key, guide: guide["language"] == q["language"],
    )
    result = flow.run(GUIDES, {"id": "q1", "text": "bike", "language": "en"})
    assert result.query_id == "q1"
    assert result.outcome == PipelineOutcome.COMPLETED
    assert sorted(result.candidates.identities) == ["a", "b"]
    assert calls[0][2]["input"] == ["bike", "cycle"]
    prompt = json.loads(calls[1][2]["messages"][1]["content"])
    assert prompt["query"] == "bike" and sorted(prompt["documents"]) == ["bike", "cycle"]
    assert "private" not in str(calls)


def test_model_stages_project_queries_and_records(endpoint):
    client, calls = endpoint
    texts = {
        "query_text": lambda q: q["text"],
        "record_text": lambda guide: guide["title"],
    }
    flow = MatchingWorkflow(
        query_id=lambda q: q["id"],
        stages={
            "semantic": semantic_stage(
                lambda chunk: client.embed("embed", chunk), top_k=2, **texts
            ),
            "model": client.reranker("rank", **texts),
        },
    )
    result = flow.run({key: GUIDES[key] for key in "ab"}, {"id": "q", "text": "bike"})
    assert result.candidates.identities == ("b", "a")
    assert calls[0][2]["input"] == ["bike", "cycle"]
    prompt = json.loads(calls[1][2]["messages"][1]["content"])
    assert prompt == {"query": "bike", "documents": ["bike", "cycle"]}


def test_the_journal_saves_the_exact_ranking_request(endpoint, tmp_path):
    client, calls = endpoint
    flow = MatchingWorkflow.lexical().then("model", client.reranker("rank"))
    spec = ExecutionManifest("v1", *resolve({}, {}, None), OBJECTIVE)
    bindings = {"catalogue": {"a": "red bike", "b": "bike"}, "catalogue_revision": "1"}
    _, tools, _ = compile_matching_workflow(flow, bindings, spec)
    session = Journal(tmp_path / "db", RULES).open("job", spec)
    tools["match"].durable({"queries": ["bike"]}, "0", session)
    with session.journal.transaction() as db:
        ((saved,),) = db.execute("select input from operations where output is not null")
    request = json.loads(saved)[0]["request"]
    ((_, _, sent),) = calls
    assert request == {**sent, "provider": client.base_url}


def test_quick_start_sends_only_the_text_of_the_records(endpoint, monkeypatch):
    client, calls = endpoint
    monkeypatch.setenv("EMBEDDING_BASE_URL", client.base_url)
    monkeypatch.setenv("CHAT_BASE_URL", client.base_url)
    guide = Path(__file__).parents[3] / "docs" / "matching-quickstart.md"
    blocks = re.findall(r"```python\n(.*?)```", guide.read_text(encoding="utf8"), re.DOTALL)
    (example,) = (block for block in blocks if "ModelAPI" in block)
    names = {}
    # The code comes from this repository's own guide.
    exec(example.replace('"chat-model"', '"rank"'), names)  # noqa: S102
    records = {
        "a": {"description": "bike", "language": "en", "owner": "private"},
        "b": {"description": "bike tools", "language": "en", "owner": "private"},
        "c": {"description": "bike", "language": "fr", "owner": "private"},
    }
    assert names["flow"].search(records, {"text": "bike", "language": "en"}) == ("b", "a")
    assert len(calls) == 2
    assert "private" not in str(calls)


@pytest.mark.parametrize("name", ["query_id", "query_text"])
def test_initial_pipeline_already_reads_the_query(endpoint, name):
    client, _ = endpoint
    initial = lexical_pipeline(
        tokenize=str.split,
        tokenizer_id="words",
        query_id=str,
        query_text=str,
        method="overlap",
        top_k=1,
    )
    with pytest.raises(ValueError, match="initial pipeline"):
        model_workflow(client, embedding_model="embed", initial=initial, **{name: str})


def test_local_embeddings_and_a_bounded_independent_chat_provider(endpoint):
    client, calls = endpoint
    chat = ModelAPI(client.base_url, "chat-only")
    records = {"a": "bike", "b": "bike repair", "c": "bike parts", "d": "hidden"}
    flow = model_workflow(
        client,
        embedding_model="embed",
        ranking_client=chat,
        ranking_model="rank",
        rerank_limit=2,
        pool_size=3,
    )
    for _ in range(2):
        result = flow.run(records, "bike", excluded=["d"])
        stages = {s.path: s.candidate_ids for s in result.stage_snapshots}
        first, second, third = stages["retrieval.hybrid"]
        assert result.candidates.identities == (second, first, third)
        prompt = json.loads(calls[-1][2]["messages"][1]["content"])
        assert prompt["documents"] == [records[first], records[second]]
    assert [auth for path, auth, body in calls] == [
        "Bearer dummy",
        "Bearer chat-only",
        "Bearer chat-only",
    ]
    assert "hidden" not in str(calls)


def test_semantic_stage_reuses_the_default_cache_across_workflows(endpoint):
    client, calls = endpoint
    flow = MatchingWorkflow.lexical().then("vectors", client.semantic("embed"))
    records = {"a": "bike", "b": "soup"}
    assert flow.search(records, "ride") == ("a", "b")
    assert model_workflow(client, embedding_model="embed").search(records, "ride")
    assert len(calls) == 1


def test_reject_incomplete_ranking_settings(endpoint):
    client, calls = endpoint
    with pytest.raises(ValueError, match="ranking_model"):
        model_workflow(client, embedding_model="embed", rerank_limit=1)
    with pytest.raises(ValueError, match="limit"):
        client.reranker("rank", limit=0)
    assert not calls


def test_error_details_redact_the_api_key(endpoint, monkeypatch):
    client, _ = endpoint
    monkeypatch.setattr(BaseHTTPRequestHandler, "error_message_format", "Unauthorised dummy")
    with pytest.raises(RuntimeError, match="HTTP 429") as error:
        client.chat("error", [])
    assert "dummy" not in str(error.value)

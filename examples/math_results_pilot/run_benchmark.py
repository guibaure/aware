"""Measure math-pilot lexical, embedding and hybrid ranking with a SQLite cache."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any

from aware.evaluation import ranking_metrics, score_saved_ranking
from aware.execution import digest, encode
from aware.matching.catalogue import SQLiteCatalogue
from aware.matching.contracts import PipelineOutcome
from aware.matching.model_api import ModelAPI, model_workflow
from aware.storage import SQLiteBenchmarkStore
from examples.math_results_pilot.pilot import DATA, Pilot, load_pilot, pipeline

CACHE = Path(__file__).resolve().parent / "results/embeddings.sqlite3"
CACHE_SHA256 = "52bfb6b643f6e18b1135e9ba0cff0c1ab382dbbe6479a172c1bfcd3ef5714942"
MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "b941bf19-mean256-v1"
DEFAULT_ENDPOINT = "http://127.0.0.1:18765/v1"


class CountingClient(ModelAPI):
    def __init__(self, base_url: str, offline: bool):
        super().__init__(base_url, "", timeout=120)
        self.offline = offline
        self.calls = 0
        self.texts = 0

    def embeddings(self, model: str, texts: list[str]) -> dict[str, Any]:
        if self.offline:
            raise RuntimeError("Embedding cache miss in offline mode")
        self.calls += 1
        self.texts += len(texts)
        return super().embeddings(model, texts)


def ranking_digest(rankings: dict[str, list[str]]) -> str:
    encoded = json.dumps(rankings, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=CACHE)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--state-dir", type=Path)
    parser.add_argument("--repetition", default="1")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--cache-sha256", default=CACHE_SHA256)
    args = parser.parse_args()
    if args.evaluate_only and not args.state_dir:
        parser.error("--evaluate-only requires --state-dir")
    if not args.repetition.strip():
        parser.error("Empty repetition")
    pilot = load_pilot(args.data)
    configuration = digest([MODEL_ID, MODEL_REVISION, args.endpoint, "hybrid-v1"])
    identity = digest([pilot.manifest, configuration])
    key = ("math-results-pilot-v1", configuration, args.repetition)
    archive = None
    saved = None
    if args.state_dir:
        path = args.state_dir / "rankings.sqlite3"
        if args.evaluate_only and not path.exists():
            parser.error("Missing ranking archive")
        archive = SQLiteBenchmarkStore(path).outputs
        if archive is None:
            parser.error("Incompatible ranking archive")
        saved = archive.load(key, identity)
    if saved is not None:
        snapshot = json.loads(saved)
    elif args.evaluate_only:
        parser.error("No rankings for this configuration and repetition")
    else:
        snapshot = execute(parser, args, pilot)
        if archive:
            archive.save(key, identity, encode(snapshot))
    stage_rankings = snapshot["rankings"]
    report = snapshot["report"]
    report["configuration"] = configuration
    report["repetition"] = args.repetition
    report["reused"] = saved is not None
    if saved is not None:
        report["embedding_api_calls"] = 0
        report["texts_sent_for_embedding"] = 0
    references = pilot.references()
    cutoffs = (1, 10, 50)
    recalls = {}
    for stage, rankings in stage_rankings.items():
        if archive:
            for case, ids in rankings.items():
                score_saved_ranking(
                    archive,
                    ("math:" + args.repetition, configuration + ":" + stage, case),
                    identity,
                    ids,
                    references.get(case),
                    evaluator="ranking-v1",
                    cutoffs=cutoffs,
                )
        metrics = ranking_metrics(rankings, references, cutoffs=cutoffs)
        recalls[stage] = {f"recall@{k}": metrics[f"R@{k}"] for k in cutoffs}
    report.update(
        {
            "macro_recall_at_k": recalls,
            "ranked_id_sha256": {
                stage: ranking_digest(rankings) for stage, rankings in stage_rankings.items()
            },
        }
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "ranked_id_sha256"},
            indent=2,
        )
    )


def execute(
    parser: argparse.ArgumentParser, args: argparse.Namespace, pilot: Pilot
) -> dict[str, Any]:
    if args.offline and not args.database.is_file():
        parser.error("Offline mode requires an existing embedding cache")
    if args.database.is_file():
        with args.database.open("rb") as file:
            if file.read(8) == b"version ":
                parser.error("The cache is still a Git LFS pointer. Run 'git lfs pull' first.")

    if args.offline and hashlib.sha256(args.database.read_bytes()).hexdigest() != args.cache_sha256:
        parser.error("Embedding cache digest mismatch")
    store = SQLiteCatalogue(args.database)
    expected_documents = {key: row["formal_type"] for key, row in pilot.results.items()}
    documents = store.documents()
    if not documents and not args.offline:
        store.upsert(
            expected_documents,
            metadata={
                key: {"name": row["declaration_name"], "source": row["source_id"]}
                for key, row in pilot.results.items()
            },
        )
        documents = store.documents()
    if documents != expected_documents:
        raise ValueError("SQLite catalogue does not match the dataset")

    client = CountingClient(args.endpoint, args.offline)
    workflow = model_workflow(
        client,
        embedding_model=MODEL_ID,
        revision=MODEL_REVISION,
        store=store,
        initial=pipeline(True),
        pool_size=50,
    )
    queries = [(key, row["query"]["formal_statement"]) for key, row in pilot.problems.items()]
    excluded_by_id = {key: row["candidate_exclusions"] for key, row in pilot.problems.items()}

    started = time.perf_counter()
    results = workflow.run_batch(documents, queries, excluded_by_id=excluded_by_id)
    elapsed = time.perf_counter() - started
    if len(results) != len(pilot.problems):
        raise RuntimeError("Workflow returned an incomplete batch")

    stage_rankings: dict[str, dict[str, list[str]]] = {
        name: {} for name in ("initial", "semantic", "hybrid")
    }
    for result in results:
        if result.outcome == PipelineOutcome.EXECUTION_FAILED:
            raise RuntimeError(f"{result.query_id}/{result.failure_stage}: {result.error}")
        for snapshot in result.stage_snapshots:
            if snapshot.path.startswith("retrieval.") and snapshot.candidate_ids is not None:
                stage = snapshot.path.removeprefix("retrieval.")
                if stage in stage_rankings:
                    ids = list(snapshot.candidate_ids[:50])
                    blocked = set(pilot.problems[result.query_id]["candidate_exclusions"])
                    if len(ids) != 50 or blocked.intersection(ids):
                        raise ValueError(f"Invalid top-50 ranking for {result.query_id}/{stage}")
                    stage_rankings[stage][result.query_id] = ids

    if any(len(rows) != len(pilot.problems) for rows in stage_rankings.values()):
        raise ValueError("One or more stages did not rank every problem")
    space = json.dumps([args.endpoint.rstrip("/"), MODEL_ID, MODEL_REVISION, "unit-f64-v1"])
    with closing(sqlite3.connect(store.path)) as connection:
        cache_entries = connection.execute(
            "SELECT count(*) FROM aware_vectors WHERE space = ?", (space,)
        ).fetchone()[0]

    report = {
        "dataset_id": "math-results-pilot-v1",
        "embedding_model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "endpoint": args.endpoint,
        "offline": args.offline,
        "elapsed_seconds": elapsed,
        "embedding_api_calls": client.calls,
        "texts_sent_for_embedding": client.texts,
        "cached_vectors_in_model_space": cache_entries,
    }
    return {"report": report, "rankings": stage_rankings}


if __name__ == "__main__":
    main()

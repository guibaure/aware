"""Search Lean statements or evaluate the complete annotated pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, cast

from aware.evaluation import EvaluationCase, EvaluationResult, recall_at_k, state_metrics
from aware.matching import MatchingWorkflow, Pipeline, PipelineOutcome, PipelineResult
from aware.matching.lexical import Method, lexical_pipeline

Row = dict[str, Any]
DATA = Path(__file__).resolve().parent / "data"
METHODS: tuple[Method, ...] = ("overlap", "idf_cosine")


@lru_cache(maxsize=2048)
def symbols(statement: str) -> frozenset[str]:
    return frozenset(re.findall(r"[^\W\d]\w+(?:\.\w+)*", statement))


def _pipeline(method: Method, k: int) -> Pipeline:
    return lexical_pipeline(
        tokenize=symbols,
        tokenizer_id="lean-identifiers-v1",
        method=method,
        top_k=k,
        query_id=lambda q: (
            hashlib.sha256(q.encode()).hexdigest()
            if isinstance(q, str)
            else cast(tuple[str, str], q)[0]
        ),
        query_text=lambda q: q if isinstance(q, str) else cast(tuple[str, str], q)[1],
    )


def pipeline(weighted: bool) -> Pipeline:
    return _pipeline("idf_cosine" if weighted else "overlap", 50)


@dataclass(frozen=True)
class Hit:
    rank: int
    id: str
    name: str
    score: float


@dataclass
class Pilot:
    root: Path
    manifest: Row
    problems: dict[str, Row]
    results: dict[str, Row]

    def read(self, name: str) -> bytes:
        raw = (self.root / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.manifest["files"][name]["sha256"]:
            raise ValueError(f"Checksum mismatch for {name}")
        return raw

    def rows(self, name: str) -> dict[str, Row]:
        rows = {}
        for i, line in enumerate(self.read(name + ".jsonl").decode().splitlines(), 1):
            try:
                row = json.loads(line)
                key = row["id"]
                if not isinstance(key, str) or not key.strip() or key in rows:
                    raise ValueError("Invalid or duplicate ID")
                if name == "problems" and (
                    not isinstance(row["query"]["formal_statement"], str)
                    or not isinstance(row["candidate_exclusions"], list)
                    or any(x not in self.results for x in row["candidate_exclusions"])
                ):
                    raise ValueError("Invalid query or exclusions")
                if name == "results" and not all(
                    isinstance(row[k], str) and row[k] for k in ("formal_type", "declaration_name")
                ):
                    raise ValueError("Invalid result")
                rows[key] = row
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"{name}.jsonl:{i}: {exc}") from exc
        if len(rows) != self.manifest["counts"][name]:
            raise ValueError(f"Unexpected {name} count")
        return rows

    def rank(self, ids: list[str], method: Method, k: int) -> tuple[PipelineResult, ...]:
        flow = MatchingWorkflow(_pipeline(method, k))
        queries = [(q, self.problems[q]["query"]["formal_statement"]) for q in ids]
        results = flow.run_batch(
            {i: r["formal_type"] for i, r in self.results.items()},
            queries,
            excluded_by_id={q: self.problems[q]["candidate_exclusions"] for q in ids},
        )
        for result in results:
            if result.outcome == PipelineOutcome.EXECUTION_FAILED:
                raise RuntimeError(
                    f"{method}/{result.query_id}/{result.failure_stage}: {result.error}"
                )
        return results

    def search(
        self, problem_id: str, *, method: Method = "idf_cosine", top_k: int = 5
    ) -> tuple[Hit, ...]:
        result = self.rank([problem_id], method, top_k)[0]
        return tuple(
            Hit(
                i,
                c.catalogue_id,
                self.results[c.catalogue_id]["declaration_name"],
                c.scores["similarity"],
            )
            for i, c in enumerate(result.candidates.candidates, 1)
        )

    def references(self) -> dict[str, set[str]]:
        self.read("sources.json")
        notice = "LICENSE-Apache-2.0.txt"
        if (self.root / notice).exists():
            self.read(notice)
        else:
            print(f"Missing notice: {notice}", file=sys.stderr)
        index = {(r["source_id"], r["declaration_name"]): k for k, r in self.results.items()}
        if len(index) != len(self.results):
            raise ValueError("Ambiguous declaration")
        expected = set()
        seen = set()
        for eid, e in self.rows("evidence").items():
            q = e["problem_id"]
            if q in seen or self.problems[q]["source_id"] != e["source_id"]:
                raise ValueError(f"Invalid evidence for {q}")
            seen.add(q)
            for ref in e["proof"]["direct_results"]:
                expected.add((q, index[e["source_id"], ref["name"]], eid))
        gold: dict[str, set[str]] = {q: set() for q in self.problems}
        for link in self.rows("links").values():
            q, r = link["problem_id"], link["result_id"]
            triple = (q, r, link["evidence_id"])
            if (
                triple not in expected
                or link["evidence_tier"] != "formal_exact"
                or r in self.problems[q]["candidate_exclusions"]
            ):
                raise ValueError(f"Invalid link {triple}")
            expected.remove(triple)
            gold[q].add(r)
        if expected or not all(gold.values()):
            raise ValueError("Incomplete references")
        return gold

    def reports(self, methods: tuple[Method, ...]) -> dict[str, Row]:
        batches = {m: self.rank(list(self.problems), m, 50) for m in methods}
        gold = self.references()
        cases = [EvaluationCase(q, None, gold[q], True) for q in self.problems]
        reports: dict[str, Row] = {}
        statuses = {
            PipelineOutcome.COMPLETED: "completed",
            PipelineOutcome.EMPTY_RETRIEVAL: "empty",
            PipelineOutcome.MATCH_REJECTED: "rejected",
            PipelineOutcome.RERANKER_ABSTAINED: "abstained",
        }
        ranks = (1, 10, 50)
        for method, batch in batches.items():
            rows = []
            rankings = {}
            for result in batch:
                q = result.query_id
                ids = result.candidates.identities
                metrics = {
                    f"recall_at_{k}": v
                    for k in ranks
                    if (v := recall_at_k(ids, gold[q], k)) is not None
                }
                rows.append(EvaluationResult(q, statuses[result.outcome], ids, metrics=metrics))
                rankings[q] = [
                    {
                        "id": i,
                        "name": self.results[i]["declaration_name"],
                        "annotated": i in gold[q],
                    }
                    for i in ids
                ]
            summary = state_metrics(cases, rows)
            if any(summary.get(f"recall_at_{k}_denominator") != len(cases) for k in ranks):
                raise ValueError("Incomplete evaluation")
            reports[method] = {
                "macro_recall": {k: summary[f"recall_at_{k}"] for k in ranks},
                "rankings": rankings,
            }
        return reports


def load_pilot(root: str | Path) -> Pilot:
    path = Path(root)
    pilot = Pilot(path, json.loads((path / "manifest.json").read_text(encoding="utf8")), {}, {})
    pilot.results = pilot.rows("results")
    pilot.problems = pilot.rows("problems")
    return pilot


def evaluate(root: Path, weighted: bool) -> Row:
    method: Method = "idf_cosine" if weighted else "overlap"
    return load_pilot(root).reports((method,))[method]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path)
    mode.add_argument("--problem")
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--method", choices=METHODS)
    args = parser.parse_args()
    if args.top_k is not None and args.top_k < 1:
        parser.error("--top-k must be positive")
    if args.problem is None and (args.top_k or args.method):
        parser.error("--top-k and --method require --problem")
    try:
        pilot = load_pilot(args.data)
        if args.problem is not None:
            if args.problem not in pilot.problems:
                parser.error(f"Unknown problem: {args.problem}")
            for hit in pilot.search(
                args.problem, method=args.method or "idf_cosine", top_k=args.top_k or 5
            ):
                print(hit.rank, hit.id, hit.name, f"{hit.score:.6f}", sep="\t")
            return
        reports = pilot.reports(METHODS)
        for name, report in reports.items():
            print(name, report["macro_recall"])
        if args.output:
            args.output.write_text(
                json.dumps(reports, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
            )
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        parser.exit(1, f"Pilot error: {exc}\n")


if __name__ == "__main__":
    main()

"""Local document review with matching, composition, and simulated approval."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

from aware import (
    ActionPolicy,
    Branch,
    ObjectiveSpec,
    RunResult,
    RunStore,
    SQLiteBenchmarkStore,
    SQLiteRunStore,
    Step,
    Subworkflow,
    WorkflowDefinition,
    WorkflowRunner,
    WorkflowTool,
)
from aware.benchmark import BenchmarkReport, BenchmarkRunner
from aware.evaluation import EvaluationCase, EvaluationResult, state_metrics
from aware.matching import (
    BuilderPreparation,
    Candidate,
    CandidateBatch,
    ComponentRegistry,
    ComponentRequirements,
    Pipeline,
    PipelineOutcome,
    PipelineSpec,
    PreparedCatalogueContext,
    PreparedQueryContext,
    RepresentationBuilder,
    RepresentationRequirement,
)

DocumentState = dict[str, object]
TOKENS = RepresentationRequirement("tokens", "casefold-words-v1")


@dataclass(frozen=True)
class Document:
    number: str
    text: str


@dataclass(frozen=True)
class ReviewRule:
    keywords: str


def _tokens(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"\w+", text.casefold()))


class RuleRetriever:
    requirements = ComponentRequirements(catalogue=(TOKENS,), query=(TOKENS,))

    def retrieve(
        self, query: PreparedQueryContext, catalogue: PreparedCatalogueContext
    ) -> CandidateBatch:
        words = cast("frozenset[str]", query.representation(TOKENS))
        rules = cast("Mapping[str, frozenset[str]]", catalogue.representation(TOKENS))
        candidates = tuple(
            Candidate(key, scores={"overlap": float(len(words & tokens))})
            for key, tokens in rules.items()
            if words & tokens
        )
        return CandidateBatch(candidates)


def document_pipeline() -> Pipeline:
    preparation = BuilderPreparation(
        (
            RepresentationBuilder(
                TOKENS,
                catalogue=lambda source, context: {
                    key: _tokens(cast(ReviewRule, rule).keywords)
                    for key, rule in context.records.items()
                },
                query=lambda query, catalogue: _tokens(cast(Document, query.source).text),
            ),
        ),
        catalogue_records=lambda source: cast("Mapping[str, object]", source),
        query_id=lambda document: cast(Document, document).number,
    )
    return Pipeline(
        PipelineSpec("documents", "rules"),
        ComponentRegistry(
            preparations={"documents": lambda parameters: preparation},
            retrievers={"rules": lambda parameters: RuleRetriever()},
        ),
    )


def document_runner(store: RunStore) -> WorkflowRunner[DocumentState]:
    pipeline = document_pipeline()
    catalogue = {
        "security": ReviewRule("security privacy"),
        "finance": ReviewRule("invoice budget"),
    }

    def classify(state: DocumentState, key: str) -> DocumentState:
        result = pipeline.run(catalogue, Document(**cast("dict[str, str]", state["document"])))
        if result.outcome == PipelineOutcome.EXECUTION_FAILED:
            raise ValueError(result.error)
        return {**state, "matched_rules": list(result.candidates.identities)}

    tools = {
        "classify": WorkflowTool("classify", classify),
        "summarize": WorkflowTool(
            "summarize",
            lambda state, key: {
                **state,
                "summary": state["document"]["text"].split(".", 1)[0].strip(),
            },
        ),
        "publish": WorkflowTool(
            "publish",
            lambda state, key: {
                **state,
                "disposition": "published",
            },
            external_effect=True,
        ),
        "reject": WorkflowTool(
            "reject",
            lambda state, key: {
                **state,
                "disposition": "rejected",
            },
        ),
    }
    review: WorkflowDefinition[DocumentState] = WorkflowDefinition(
        "review-v1",
        (
            Step("summarize", "summarize", "publish"),
            Step("publish", "publish"),
        ),
        "summarize",
        ObjectiveSpec("publish-summary-v1", {"published_summary": "published-summary-v1"}),
    )
    definition = WorkflowDefinition(
        "document-review-v1",
        (
            Step("classify", "classify", "route"),
            Branch(
                "route",
                lambda state: "review" if state["matched_rules"] else "reject",
                ("review", "reject"),
            ),
            Subworkflow("review", review),
            Step("reject", "reject"),
        ),
        "classify",
        ObjectiveSpec("document-review-v1", {"decided": "decided-v1"}),
    )
    return WorkflowRunner(
        tools,
        store,
        definition=definition,
        policies={"publish": ActionPolicy.APPROVAL},
        max_steps=4,
        rules={
            "decided-v1": lambda state, observations: "disposition" in state,
            "published-summary-v1": lambda state, observations: (
                bool(state["summary"]) and state["disposition"] == "published"
            ),
        },
    )


def evaluate_document(case: EvaluationCase, result: RunResult[DocumentState]) -> EvaluationResult:
    if result.status != "completed":
        return EvaluationResult(case.case_id, "failed")
    observed = {name: result.state[name] for name in ("disposition", "matched_rules")}
    return EvaluationResult(
        case.case_id,
        "completed",
        metrics={
            "state_valid": float(observed == case.reference),
        },
    )


def run_demo(directory: str | Path) -> BenchmarkReport:
    """Simulate approval locally; the publish tool only returns a new state."""
    directory = Path(directory)
    store = SQLiteRunStore(directory / "workflows.sqlite3")

    def execute(configuration: object, document: object) -> dict[str, object]:
        runner = document_runner(store)
        result = runner.start({"document": document})
        if result.status == "awaiting_approval":
            result = document_runner(store).resume(result.run_id, approve=True)
        return asdict(result)

    cases = (
        EvaluationCase(
            "review",
            {"number": "memo-1", "text": "Privacy review. Local example."},
            {"disposition": "published", "matched_rules": ["security"]},
            True,
        ),
        EvaluationCase(
            "reject",
            {"number": "memo-2", "text": "Lunch menu."},
            {"disposition": "rejected", "matched_rules": []},
            True,
        ),
    )
    return BenchmarkRunner(
        SQLiteBenchmarkStore(directory / "benchmark.sqlite3"),
        dataset_id="documents-v1",
        workflow_id="document-review-v1",
        evaluator_id="document-state-v1",
        execute=execute,
        evaluate=lambda case, output: evaluate_document(case, RunResult(**output)),
        aggregate=state_metrics,
    ).run("document-demo", cases, {"local": {}})


if __name__ == "__main__":
    with TemporaryDirectory(prefix="aware-document-review-") as directory:
        print(json.dumps(run_demo(directory).metrics, sort_keys=True))

"""Project independent candidate matching contracts and execution."""

from aware.matching.contracts import (
    Candidate,
    CandidateBatch,
    ComponentRequirements,
    ComponentSelection,
    MatchResult,
    PipelineOutcome,
    PipelineResult,
    PipelineSpec,
    Preparation,
    PreparationProvenance,
    PreparedCatalogueContext,
    PreparedQueryContext,
    RepresentationRequirement,
    RerankResult,
    StageOutcome,
    StageSnapshot,
)
from aware.matching.engine import ComponentRegistry, Pipeline
from aware.matching.execution import compile_matching_workflow
from aware.matching.filtering import Decision, FilterResult, filter_stage, require_representation
from aware.matching.preparation import (
    BuilderPreparation,
    PreparedRepresentation,
    RepresentationBuilder,
)
from aware.matching.retrieval import FusionRetriever, RefinedRetriever
from aware.matching.transitions import model_call
from aware.matching.workflow import (
    MatchContext,
    MatchingWorkflow,
    MatchStage,
    index_records,
    reciprocal_rank_fusion,
    rerank_stage,
    scoring_stage,
)

__all__ = [
    "BuilderPreparation",
    "Candidate",
    "CandidateBatch",
    "ComponentRegistry",
    "ComponentRequirements",
    "ComponentSelection",
    "Decision",
    "FilterResult",
    "FusionRetriever",
    "MatchContext",
    "MatchResult",
    "MatchStage",
    "MatchingWorkflow",
    "Pipeline",
    "PipelineOutcome",
    "PipelineResult",
    "PipelineSpec",
    "Preparation",
    "PreparationProvenance",
    "PreparedCatalogueContext",
    "PreparedQueryContext",
    "PreparedRepresentation",
    "RefinedRetriever",
    "RepresentationBuilder",
    "RepresentationRequirement",
    "RerankResult",
    "StageOutcome",
    "StageSnapshot",
    "compile_matching_workflow",
    "filter_stage",
    "index_records",
    "model_call",
    "reciprocal_rank_fusion",
    "require_representation",
    "rerank_stage",
    "scoring_stage",
]

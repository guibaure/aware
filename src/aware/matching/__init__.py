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
from aware.matching.preparation import (
    BuilderPreparation,
    PreparedRepresentation,
    RepresentationBuilder,
)
from aware.matching.retrieval import FusionRetriever, RefinedRetriever

from .workflow import (
    MatchContext,
    MatchingWorkflow,
    MatchStage,
    reciprocal_rank_fusion,
    rerank_stage,
    scoring_stage,
)

__all__ = [
    "reciprocal_rank_fusion",
    "rerank_stage",
    "MatchContext",
    "MatchingWorkflow",
    "MatchStage",
    "scoring_stage",
    "BuilderPreparation",
    "PreparedRepresentation",
    "RepresentationBuilder",
    "Preparation",
    "PreparationProvenance",
    "RepresentationRequirement",
    "Candidate",
    "CandidateBatch",
    "ComponentRegistry",
    "ComponentRequirements",
    "ComponentSelection",
    "FusionRetriever",
    "MatchResult",
    "Pipeline",
    "PipelineOutcome",
    "PipelineResult",
    "PipelineSpec",
    "PreparedCatalogueContext",
    "PreparedQueryContext",
    "RefinedRetriever",
    "RerankResult",
    "StageOutcome",
    "StageSnapshot",
]

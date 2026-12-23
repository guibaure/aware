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
    "index_records",
    "reciprocal_rank_fusion",
    "rerank_stage",
    "scoring_stage",
]

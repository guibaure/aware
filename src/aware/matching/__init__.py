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
from aware.matching.engine import (
    ComponentRegistry,
    Pipeline,
)

__all__ = [
    "Candidate",
    "CandidateBatch",
    "ComponentRegistry",
    "ComponentRequirements",
    "ComponentSelection",
    "MatchResult",
    "Pipeline",
    "PipelineOutcome",
    "PipelineResult",
    "PipelineSpec",
    "Preparation",
    "PreparationProvenance",
    "PreparedCatalogueContext",
    "PreparedQueryContext",
    "RepresentationRequirement",
    "RerankResult",
    "StageOutcome",
    "StageSnapshot",
]

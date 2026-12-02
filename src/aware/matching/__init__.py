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
from aware.matching.preparation import (
    BuilderPreparation,
    PreparedRepresentation,
    RepresentationBuilder,
)

__all__ = [
    "BuilderPreparation",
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
    "PreparedRepresentation",
    "RepresentationBuilder",
    "RepresentationRequirement",
    "RerankResult",
    "StageOutcome",
    "StageSnapshot",
]

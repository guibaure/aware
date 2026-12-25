"""Retrievers made from other retrievers."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Protocol

from aware.matching.contracts import (
    CandidateBatch,
    ComponentRequirements,
    PreparedCatalogueContext,
    PreparedQueryContext,
    Retriever,
    StageOutcome,
    StageSnapshot,
    StageTraceError,
)
from aware.matching.transitions import RecoveryError, checkpoint


class CandidateAssessor(Protocol):
    """Rescores or filters the candidates of a retriever. It cannot add any.

    Attributes:
        requirements: The representations that the component reads.
    """

    requirements: ComponentRequirements

    def assess(
        self,
        query: PreparedQueryContext,
        catalogue: PreparedCatalogueContext,
        candidates: CandidateBatch,
    ) -> CandidateBatch:
        """Return the retained candidates, best first."""
        ...


def _requirements(component: object, name: str) -> ComponentRequirements:
    requirements = getattr(component, "requirements", ComponentRequirements())
    if not isinstance(requirements, ComponentRequirements):
        raise ValueError(f"{name} requirements must be ComponentRequirements")
    return requirements


class RefinedRetriever:
    """Retrieves with one component, then assesses the first candidates with another.

    Args:
        generator: Proposes the candidates.
        assessor: Rescores or filters them.
        pool_limit: Number of candidates to assess.

    Raises:
        ValueError: If the limit is not positive, or a component does not implement its
            contract.
    """

    def __init__(self, generator: Retriever, assessor: CandidateAssessor, *, pool_limit: int):
        if pool_limit <= 0:
            raise ValueError("refined retrieval pool limit must be positive")
        if not callable(getattr(generator, "retrieve", None)):
            raise ValueError("refined retrieval generator must implement retrieve")
        if not callable(getattr(assessor, "assess", None)):
            raise ValueError("refined retrieval assessor must implement assess")
        self.generator = generator
        self.assessor = assessor
        self.pool_limit = pool_limit
        self.requirements = ComponentRequirements.union(
            (
                _requirements(generator, "generator"),
                _requirements(assessor, "assessor"),
            )
        )

    def retrieve(
        self,
        query: PreparedQueryContext,
        catalogue: PreparedCatalogueContext,
    ) -> CandidateBatch:
        """Return the assessed candidates, with a snapshot of each step.

        Raises:
            StageTraceError: If the assessor fails or adds a candidate, or if a component does
                not return a CandidateBatch.
        """
        try:
            generated = checkpoint("generator", self.generator.retrieve, query, catalogue)
        except StageTraceError as exc:
            raise StageTraceError(
                str(exc),
                tuple(
                    StageSnapshot(
                        f"generator.{snapshot.path}", snapshot.outcome, snapshot.candidate_ids
                    )
                    for snapshot in exc.snapshots
                ),
            ) from exc
        if not isinstance(generated, CandidateBatch):
            raise StageTraceError(
                "refined retrieval generator must return CandidateBatch",
                (StageSnapshot("generated", StageOutcome.FAILED, None),),
            )
        snapshots = [
            *(
                StageSnapshot(
                    f"generator.{snapshot.path}", snapshot.outcome, snapshot.candidate_ids
                )
                for snapshot in generated.snapshots
            ),
            StageSnapshot(
                "generated",
                StageOutcome.COMPLETED if generated.candidates else StageOutcome.EMPTY,
                generated.identities,
            ),
        ]
        limited = CandidateBatch(
            generated.candidates[: self.pool_limit],
            generated.source_provenance,
        )
        snapshots.append(
            StageSnapshot(
                "limited",
                StageOutcome.COMPLETED if limited.candidates else StageOutcome.EMPTY,
                limited.identities,
            )
        )
        if not limited.candidates:
            snapshots.append(StageSnapshot("assessment", StageOutcome.SKIPPED, None))
            return CandidateBatch(limited.candidates, limited.source_provenance, tuple(snapshots))
        try:
            assessed = checkpoint("assessment", self.assessor.assess, query, catalogue, limited)
        except RecoveryError:
            raise
        except Exception as exc:
            snapshots.append(StageSnapshot("assessment", StageOutcome.FAILED, None))
            raise StageTraceError(str(exc), snapshots) from exc
        if not isinstance(assessed, CandidateBatch):
            snapshots.append(StageSnapshot("assessment", StageOutcome.FAILED, None))
            raise StageTraceError(
                "refined retrieval assessor must return CandidateBatch", snapshots
            )
        unknown = set(assessed.identities) - set(limited.identities)
        if unknown:
            snapshots.append(StageSnapshot("assessment", StageOutcome.FAILED, None))
            raise StageTraceError(
                f"refined retrieval assessor introduced candidate {min(unknown)!r}", snapshots
            )
        snapshots.append(
            StageSnapshot(
                "assessment",
                StageOutcome.COMPLETED if assessed.candidates else StageOutcome.EMPTY,
                assessed.identities,
            )
        )
        return CandidateBatch(
            assessed.candidates,
            {**limited.source_provenance, **assessed.source_provenance},
            tuple(snapshots),
        )


class FusionRetriever:
    """Runs several retrievers and fuses their rankings.

    Args:
        children: The retrievers, by name.
        fusion: Combines the batches, given by retriever name, into one. It cannot add
            candidates.

    Raises:
        ValueError: If there is no retriever, a name is empty, or a component does not
            implement its contract.
    """

    def __init__(
        self,
        children: Mapping[str, Retriever],
        fusion: Callable[[Mapping[str, CandidateBatch]], CandidateBatch],
    ):
        if not children or any(not name for name in children):
            raise ValueError("fusion retrieval requires named child retrievers")
        if not callable(fusion):
            raise ValueError("fusion retrieval requires a fusion function")
        if any(not callable(getattr(child, "retrieve", None)) for child in children.values()):
            raise ValueError("fusion retrieval child must implement retrieve")
        self.children = dict(children)
        self.fusion = fusion
        self.requirements = ComponentRequirements.union(
            tuple(_requirements(child, name) for name, child in self.children.items())
        )

    def retrieve(
        self,
        query: PreparedQueryContext,
        catalogue: PreparedCatalogueContext,
    ) -> CandidateBatch:
        """Return the fused candidates, with a snapshot of each retriever.

        Raises:
            StageTraceError: If a retriever or the fusion fails, or returns an invalid batch.
        """
        generated = {}
        snapshots: list[StageSnapshot] = []
        for name, child in self.children.items():
            try:
                batch = checkpoint("child:" + name, child.retrieve, query, catalogue)
            except StageTraceError as exc:
                snapshots.extend(
                    StageSnapshot(
                        f"children.{name}.{snapshot.path}", snapshot.outcome, snapshot.candidate_ids
                    )
                    for snapshot in exc.snapshots
                )
                snapshots.append(StageSnapshot(f"children.{name}", StageOutcome.FAILED, None))
                raise StageTraceError(str(exc), snapshots) from exc
            except RecoveryError:
                raise
            except Exception as exc:
                snapshots.append(StageSnapshot(f"children.{name}", StageOutcome.FAILED, None))
                raise StageTraceError(str(exc), snapshots) from exc
            if not isinstance(batch, CandidateBatch):
                snapshots.append(StageSnapshot(f"children.{name}", StageOutcome.FAILED, None))
                raise StageTraceError(
                    "fusion retrieval child must return CandidateBatch", snapshots
                )
            snapshots.extend(
                StageSnapshot(
                    f"children.{name}.{snapshot.path}", snapshot.outcome, snapshot.candidate_ids
                )
                for snapshot in batch.snapshots
            )
            snapshots.append(
                StageSnapshot(
                    f"children.{name}",
                    StageOutcome.COMPLETED if batch.candidates else StageOutcome.EMPTY,
                    batch.identities,
                )
            )
            generated[name] = batch
        if any(not isinstance(batch, CandidateBatch) for batch in generated.values()):
            raise TypeError("fusion retrieval children must return CandidateBatch")
        try:
            fused = checkpoint("fusion", self.fusion, generated)
        except RecoveryError:
            raise
        except Exception as exc:
            snapshots.append(StageSnapshot("fusion", StageOutcome.FAILED, None))
            raise StageTraceError(str(exc), snapshots) from exc
        if not isinstance(fused, CandidateBatch):
            snapshots.append(StageSnapshot("fusion", StageOutcome.FAILED, None))
            raise StageTraceError("fusion function must return CandidateBatch", snapshots)
        allowed = {key for batch in generated.values() for key in batch.identities}
        unknown = set(fused.identities) - allowed
        if unknown:
            snapshots.append(StageSnapshot("fusion", StageOutcome.FAILED, None))
            raise StageTraceError(
                f"fusion function introduced candidate {min(unknown)!r}", snapshots
            )
        snapshots.append(
            StageSnapshot(
                "fusion",
                StageOutcome.COMPLETED if fused.candidates else StageOutcome.EMPTY,
                fused.identities,
            )
        )
        return CandidateBatch(
            fused.candidates,
            {
                "children": {
                    name: dict(batch.source_provenance) for name, batch in generated.items()
                },
                **fused.source_provenance,
            },
            tuple(snapshots),
        )

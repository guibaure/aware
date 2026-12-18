"""Reusable representation builders for application-defined catalogues and queries."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import cast

from aware.matching.contracts import (
    ComponentRequirements,
    PreparationProvenance,
    PreparedCatalogueContext,
    PreparedQueryContext,
    RepresentationRequirement,
)


@dataclass(frozen=True)
class PreparedRepresentation:
    """A representation, with what its builder reports about it.

    A builder with nothing to report can return the bare value.

    Attributes:
        value: The representation.
        input_identity: Identity of the input that it represents.
        cache_provenance: Details about the cache of the builder.
        records: Records that replace those of the catalogue. Only a catalogue builder can
            set them.
    """

    value: object
    input_identity: str = ""
    cache_provenance: Mapping[str, object] = field(default_factory=dict)
    records: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        if self.records is not None:
            object.__setattr__(self, "records", MappingProxyType(dict(self.records)))
        object.__setattr__(
            self, "cache_provenance", MappingProxyType(dict(self.cache_provenance or {}))
        )


@dataclass(frozen=True)
class RepresentationBuilder:
    """The functions that build one representation.

    A function left as None means that the builder cannot serve that lifecycle.

    Attributes:
        requirement: The representation to build.
        catalogue: Builds it from the catalogue and the context prepared so far.
        batch_query: Builds it for a whole batch, and returns one value per query.
        query: Builds it for one query.
    """

    requirement: RepresentationRequirement
    catalogue: Callable[[object, PreparedCatalogueContext], object] | None = None
    batch_query: (
        Callable[[Sequence[PreparedQueryContext], PreparedCatalogueContext], Sequence[object]]
        | None
    ) = None
    query: Callable[[PreparedQueryContext, PreparedCatalogueContext], object] | None = None


class BuilderPreparation:
    """A preparation component made of one builder per representation.

    Builders run in the given order, so one can use the representations of those before it.

    Args:
        builders: The builders.
        catalogue_records: Returns the records of a catalogue, by identifier.
        query_id: Returns the identifier of a query.
        query_projection: Returns the part of a query to expose. All of it by default.

    Raises:
        ValueError: If two builders share a representation.
    """

    def __init__(
        self,
        builders: Sequence[RepresentationBuilder],
        *,
        catalogue_records: Callable[[object], Mapping[str, object]],
        query_id: Callable[[object], str],
        query_projection: Callable[[object], object] | None = None,
    ):
        self.builders = tuple(builders)
        identities = [builder.requirement.identity for builder in self.builders]
        if len(identities) != len(set(identities)):
            raise ValueError("preparation builders contain duplicate representation identities")
        self._by_identity = {builder.requirement.identity: builder for builder in self.builders}
        self.catalogue_records = catalogue_records
        self._query_id = query_id
        self.query_projection = query_projection or (lambda query: query)

    def query_id(self, query: object) -> str:
        """Return the identifier of a query.

        Raises:
            ValueError: If it is empty or is not a string.
        """
        value = self._query_id(query)
        if not isinstance(value, str) or not value.strip():
            raise ValueError("each query must have a non-empty query_id")
        return value

    def validate_requirements(self, requirements: ComponentRequirements) -> None:
        """Check that a builder can serve each requirement in its lifecycle.

        Raises:
            ValueError: If there is none.
        """
        for lifecycle in ("catalogue", "batch_query", "query"):
            for requirement in getattr(requirements, lifecycle):
                builder = self._by_identity.get(requirement.identity)
                if builder is None or getattr(builder, lifecycle) is None:
                    raise ValueError(
                        f"preparation cannot build {requirement.name!r} during {lifecycle}"
                    )

    def prepare_catalogue(
        self, catalogue: object, requirements: tuple[RepresentationRequirement, ...]
    ) -> PreparedCatalogueContext:
        """Read the records and build the required catalogue representations.

        Raises:
            ValueError: If no builder can serve a requirement.
        """
        records = self.catalogue_records(catalogue)
        context = PreparedCatalogueContext(
            catalogue,
            records,
            provenance=PreparationProvenance("catalogue"),
        )
        for builder in self._selected(requirements, "catalogue"):
            result = _prepared(cast("Callable[..., object]", builder.catalogue)(catalogue, context))
            representations = {
                **context.representations,
                builder.requirement.identity: result.value,
            }
            context = replace(
                context,
                records=result.records if result.records is not None else context.records,
                representations=representations,
                provenance=_updated_provenance(context.provenance, builder.requirement, result),
            )
        return context

    def prepare_batch(
        self,
        queries: Sequence[object],
        catalogue: PreparedCatalogueContext,
        requirements: tuple[RepresentationRequirement, ...],
    ) -> tuple[PreparedQueryContext, ...]:
        """Build the required representations for a whole batch.

        Returns:
            One context per query, in the order of the queries.

        Raises:
            TypeError: If a builder does not return a sequence.
            ValueError: If a builder does not return one value per query, or if no builder can
                serve a requirement.
        """
        contexts = tuple(
            PreparedQueryContext(
                self.query_id(query),
                self.query_projection(query),
                provenance=PreparationProvenance("batch"),
            )
            for query in queries
        )
        for builder in self._selected(requirements, "batch_query"):
            results = cast("Callable[..., object]", builder.batch_query)(contexts, catalogue)
            if isinstance(results, (str, bytes)) or not isinstance(results, Sequence):
                raise TypeError(
                    f"batch builder {builder.requirement.name!r} must return a sequence"
                )
            if len(results) != len(contexts):
                raise ValueError(
                    f"batch builder {builder.requirement.name!r} returned {len(results)} "
                    f"values for {len(contexts)} queries"
                )
            contexts = tuple(
                _with_query_representation(context, builder.requirement, _prepared(value), "batch")
                for context, value in zip(contexts, results, strict=True)
            )
        return contexts

    def prepare_query(
        self,
        query: PreparedQueryContext,
        catalogue: PreparedCatalogueContext,
        requirements: tuple[RepresentationRequirement, ...],
    ) -> PreparedQueryContext:
        """Add the required representations of one query to those of its batch.

        Raises:
            ValueError: If no builder can serve a requirement.
        """
        context = replace(query, provenance=replace(query.provenance, lifecycle="query"))
        for builder in self._selected(requirements, "query"):
            result = _prepared(cast("Callable[..., object]", builder.query)(context, catalogue))
            context = _with_query_representation(context, builder.requirement, result, "query")
        return context

    def _selected(
        self,
        requirements: tuple[RepresentationRequirement, ...],
        lifecycle: str,
    ) -> tuple[RepresentationBuilder, ...]:
        requested = {item.identity for item in requirements}
        unavailable = [
            requirement
            for requirement in requirements
            if requirement.identity not in self._by_identity
            or getattr(self._by_identity[requirement.identity], lifecycle) is None
        ]
        if unavailable:
            names = ", ".join(sorted({item.name for item in unavailable}))
            raise ValueError(f"preparation cannot build {names!r} during {lifecycle}")
        return tuple(
            builder
            for builder in self.builders
            if builder.requirement.identity in requested and getattr(builder, lifecycle) is not None
        )


def _prepared(value: object) -> PreparedRepresentation:
    return value if isinstance(value, PreparedRepresentation) else PreparedRepresentation(value)


def _updated_provenance(
    current: PreparationProvenance,
    requirement: RepresentationRequirement,
    result: PreparedRepresentation,
) -> PreparationProvenance:
    cache = dict(current.cache_provenance)
    if result.cache_provenance:
        cache[requirement.identity] = dict(result.cache_provenance)
    identities = tuple(dict.fromkeys((*current.representation_identities, requirement.identity)))
    return PreparationProvenance(
        current.lifecycle,
        result.input_identity or current.input_identity,
        identities,
        cache,
    )


def _with_query_representation(
    context: PreparedQueryContext,
    requirement: RepresentationRequirement,
    result: PreparedRepresentation,
    lifecycle: str,
) -> PreparedQueryContext:
    representations = {**context.representations, requirement.identity: result.value}
    provenance = _updated_provenance(
        replace(context.provenance, lifecycle=lifecycle), requirement, result
    )
    return replace(context, representations=representations, provenance=provenance)

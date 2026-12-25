"""Explicit codec for matching results and JSON-compatible application data."""

import json
from collections.abc import Mapping
from dataclasses import fields
from typing import Any

from aware.execution import encode
from aware.matching.contracts import (
    Candidate,
    CandidateBatch,
    Decision,
    MatchResult,
    PipelineBatchResult,
    PipelineOutcome,
    PipelineResult,
    PreparationProvenance,
    PreparedCatalogueContext,
    PreparedQueryContext,
    RerankResult,
    StageOutcome,
    StageSnapshot,
)
from aware.matching.filtering import FilterResult
from aware.matching.lexical import _LexicalFeatures

TYPES: dict[str, Any] = {
    t.__name__: t
    for t in (
        Candidate,
        CandidateBatch,
        PipelineResult,
        MatchResult,
        RerankResult,
        StageSnapshot,
        Decision,
        FilterResult,
        PreparationProvenance,
        PreparedQueryContext,
        PreparedCatalogueContext,
        PipelineBatchResult,
        _LexicalFeatures,
    )
}


def pack(value: Any) -> Any:
    """Reject arbitrary Python objects."""
    if type(value) in TYPES.values():
        return [
            type(value).__name__,
            {field.name: pack(getattr(value, field.name)) for field in fields(value)},
        ]
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("Expected string keys")
        return ["mapping", [[key, pack(v)] for key, v in value.items()]]
    if isinstance(value, frozenset) and all(isinstance(v, str) for v in value):
        return ["terms", sorted(value)]
    if isinstance(value, (tuple, list)):
        return [type(value).__name__, [pack(v) for v in value]]
    if isinstance(value, (StageOutcome, PipelineOutcome)):
        return [type(value).__name__, value.value]
    if value is None or type(value) in (str, int, float, bool):
        return ["scalar", value]
    raise TypeError("Unsupported checkpoint value")


def unpack(pair: Any) -> Any:
    """Reconstruct only approved types."""
    tag, data = pair
    if tag == "scalar":
        return data
    if tag in ("StageOutcome", "PipelineOutcome"):
        return (StageOutcome if tag == "StageOutcome" else PipelineOutcome)(data)
    if tag == "terms":
        return frozenset(data)
    if tag == "mapping":
        return {k: unpack(v) for k, v in data}
    if tag == "tuple":
        return tuple(map(unpack, data))
    if tag == "list":
        return list(map(unpack, data))
    values = {k: unpack(v) for k, v in data.items()}
    return TYPES[tag](**values)


class MatchingCodec:
    """Serialise matching outputs with explicit type tags."""

    def encode(self, value: Any) -> str:
        """Create a JSON checkpoint."""
        return encode(pack(value))

    def decode(self, text: str) -> Any:
        """Load a checkpoint."""
        return unpack(json.loads(text))

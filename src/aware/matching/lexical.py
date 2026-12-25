"""Binary term overlap and smoothed IDF cosine retrieval."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Literal, cast

from aware.matching.contracts import (
    Candidate,
    CandidateBatch,
    ComponentRequirements,
    PipelineSpec,
    PreparedCatalogueContext,
    PreparedQueryContext,
    RepresentationRequirement,
)
from aware.matching.engine import ComponentRegistry, Pipeline
from aware.matching.preparation import BuilderPreparation, RepresentationBuilder

Method = Literal["overlap", "idf_cosine"]
Terms = frozenset[str]


@dataclass(frozen=True)
class _LexicalFeatures:
    docs: dict[str, Terms]
    weights: dict[str, float]
    masses: dict[str, float]

    def mass(self, terms: Terms) -> float:
        return math.fsum(self.weights.get(t, 1.0) for t in terms)


def lexical_pipeline(
    *,
    tokenize: Callable[[str], Iterable[str]],
    tokenizer_id: str,
    query_id: Callable[[object], str],
    query_text: Callable[[object], str],
    method: Method,
    top_k: int,
    record_text: Callable[[object], str] | None = None,
    include_zero: bool = True,
) -> Pipeline:
    """Build a pipeline that ranks texts by the terms they share with a query.

    A term counts once per text, however often it occurs. Texts that share no term score
    zero and come last.

    Args:
        tokenize: Splits a text into terms.
        tokenizer_id: Name and version of the tokeniser and of `record_text`.
        query_id: Returns the identifier of a query.
        query_text: Returns the text of a query.
        method: "overlap" counts the shared terms. "idf_cosine" gives rare terms more weight
            and corrects for the number of terms in each text.
        top_k: Number of candidates to return.
        record_text: Returns the text of a record. By default, the records are texts.
        include_zero: Keep records that share no term with the query.

    Returns:
        The pipeline. Its candidates carry a `similarity` score.

    Raises:
        ValueError: If the method is unknown, or `top_k` is not a positive integer.
    """
    if type(top_k) is not int or top_k <= 0 or method not in ("overlap", "idf_cosine"):
        raise ValueError("Invalid method or top_k")
    req = RepresentationRequirement("terms", tokenizer_id, parameters={"method": method})

    def record_terms(record: object) -> Terms:
        return frozenset(tokenize(record_text(record) if record_text else cast(str, record)))

    def prepare(records: Mapping[str, object]) -> _LexicalFeatures:
        docs = {k: record_terms(v) for k, v in records.items()}
        weights: dict[str, float] = {}
        if method == "idf_cosine":
            counts = Counter(t for doc in docs.values() for t in doc)
            weights = {
                t: (1 + math.log((1 + len(records)) / (1 + n))) ** 2 for t, n in counts.items()
            }
        features = _LexicalFeatures(docs, weights, {})
        if weights:
            features.masses.update({k: features.mass(doc) for k, doc in docs.items()})
        return features

    class Retriever:
        requirements = ComponentRequirements(catalogue=(req,), query=(req,))

        def retrieve(
            self, query: PreparedQueryContext, catalogue: PreparedCatalogueContext
        ) -> CandidateBatch:
            index = cast(_LexicalFeatures, catalogue.representation(req))
            terms = cast(Terms, query.representation(req))
            norm = index.mass(terms) if method == "idf_cosine" else 0
            scores = {}
            for key, doc in index.docs.items():
                shared = terms & doc
                if not shared and not include_zero:
                    continue
                score = float(len(shared))
                if shared and method == "idf_cosine":
                    score = index.mass(shared) / math.sqrt(norm * index.masses[key])
                scores[key] = score
            order = sorted(scores, key=lambda key: (-scores[key], key))
            return CandidateBatch(
                tuple(Candidate(k, scores={"similarity": scores[k]}) for k in order[:top_k])
            )

    prep = BuilderPreparation(
        (
            RepresentationBuilder(
                req,
                catalogue=lambda _, ctx: prepare(ctx.records),
                query=lambda ctx, _: frozenset(tokenize(cast(str, ctx.source))),
            ),
        ),
        catalogue_records=lambda source: cast(Mapping[str, object], source),
        query_id=query_id,
        query_projection=query_text,
    )
    return Pipeline(
        PipelineSpec("terms", method),
        ComponentRegistry(
            preparations={"terms": lambda _: prep}, retrievers={method: lambda _: Retriever()}
        ),
    )

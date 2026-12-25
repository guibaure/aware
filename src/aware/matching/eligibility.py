"""Execute independent queries against their eligible catalogue views."""

from collections.abc import Collection, Mapping, Sequence

from aware.execution import digest
from aware.matching.contracts import PipelineResult
from aware.matching.engine import Pipeline
from aware.matching.transitions import checkpoint


def run_excluding(
    pipeline: Pipeline,
    catalogue: Mapping[str, object],
    queries: Sequence[object],
    *,
    excluded_by_id: Mapping[str, Collection[str]],
) -> tuple[PipelineResult, ...]:
    """Run each query against the catalogue without the records that it must not see.

    Queries with the same exclusions share one batch.

    Args:
        pipeline: The pipeline to run.
        catalogue: The records, by identifier.
        queries: The queries, each with its own identifier.
        excluded_by_id: Identifiers of the records to hide, by query identifier.

    Returns:
        One result per query, in order.

    Raises:
        ValueError: If a query identifier is empty, repeated or unknown, if an exclusion
            names an unknown record, or if the pipeline returns a hidden one.
    """
    groups: dict[frozenset[str], list[object]] = {}
    keys: dict[str, None] = {}
    for query in queries:
        key = pipeline.preparation.query_id(query)
        if not key.strip() or key in keys:
            raise ValueError("Invalid or duplicate query ID")
        keys[key] = None
        raw = excluded_by_id.get(key, ())
        if isinstance(raw, (str, bytes)) or any(x not in catalogue for x in raw):
            raise ValueError(f"Invalid exclusions for {key}")
        groups.setdefault(frozenset(raw), []).append(query)
    if excluded_by_id.keys() - keys.keys():
        raise ValueError("Unknown query in exclusions")
    results = {}
    for excluded, group in groups.items():
        view = {k: v for k, v in catalogue.items() if k not in excluded}
        for result in checkpoint(
            "view:" + digest(sorted(excluded)), pipeline.run_batch, view, group
        ).results:
            if any(k not in view for k in result.retrieval.identities):
                raise ValueError("Ineligible candidate returned")
            results[result.query_id] = result
    return tuple(results[k] for k in keys)

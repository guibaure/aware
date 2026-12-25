"""Compile trusted matching bindings into checkpointed workflow tools."""

from collections.abc import Mapping
from typing import Any

from aware.contracts import Step, WorkflowDefinition, WorkflowTool
from aware.execution import ExecutionManifest, digest
from aware.matching.checkpoints import MatchingCodec
from aware.matching.engine import Pipeline
from aware.matching.workflow import MatchingWorkflow


def compile_matching_workflow(
    pipeline: MatchingWorkflow | Pipeline, bindings: Mapping[str, Any], manifest: ExecutionManifest
) -> tuple[WorkflowDefinition[Any], dict[str, WorkflowTool[Any]], MatchingCodec]:
    """Bind a catalogue and expose one durable step per query batch.

    Input contains queries and optional excluded_by_id. Opaque components inside a
    batch share its recovery boundary. Declare external_effect for billable batches.
    """
    flow = pipeline if isinstance(pipeline, MatchingWorkflow) else MatchingWorkflow(pipeline)

    def match(state: Any, key: str) -> Any:
        results = flow.run_batch(
            bindings["catalogue"], state["queries"], excluded_by_id=state.get("excluded_by_id")
        )
        return {**state, "results": results}

    identity = digest([vars(manifest), bindings["catalogue_revision"]])
    definition: WorkflowDefinition[Any] = WorkflowDefinition(
        identity, (Step("match", "match"),), "match"
    )
    return (
        definition,
        {
            "match": WorkflowTool(
                "match", match, external_effect=bindings.get("external_effect", True)
            )
        },
        MatchingCodec(),
    )

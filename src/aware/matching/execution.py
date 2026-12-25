"""Compile trusted matching bindings into checkpointed workflow tools."""

from collections.abc import Mapping
from dataclasses import asdict
from typing import Any

from aware.contracts import Step, WorkflowDefinition, WorkflowTool
from aware.execution import ExecutionManifest, Session, digest
from aware.matching.checkpoints import MatchingCodec
from aware.matching.engine import Pipeline
from aware.matching.transitions import Scope, checkpoint, recording
from aware.matching.workflow import MatchingWorkflow


def compile_matching_workflow(
    pipeline: MatchingWorkflow | Pipeline, bindings: Mapping[str, Any], manifest: ExecutionManifest
) -> tuple[WorkflowDefinition[Any], dict[str, WorkflowTool[Any]], MatchingCodec]:
    """Bind a catalogue and checkpoint each transition within a batch.

    The workflow has the objective of its manifest.

    Input contains queries and optional excluded_by_id. Use model_stages to
    identify opaque components making one billable call per invocation.
    """
    flow = pipeline if isinstance(pipeline, MatchingWorkflow) else MatchingWorkflow(pipeline)

    def match(state: Any, key: str) -> Any:
        results = flow.run_batch(
            bindings["catalogue"], state["queries"], excluded_by_id=state.get("excluded_by_id")
        )
        return {**state, "results": results}

    models = tuple(bindings.get("model_stages", ()))
    identity = digest([asdict(manifest), bindings["catalogue_revision"], models, "matching-v2"])

    def durable(state: Any, key: str, session: Session) -> Any:
        codec = MatchingCodec()
        root = "match/" + key
        inputs = digest([identity, codec.encode(state)])
        scope = Scope(session, root, inputs, models, identity, root)
        with recording(scope):
            return checkpoint("result", match, state, key)

    definition: WorkflowDefinition[Any] = WorkflowDefinition(
        identity, (Step("match", "match"),), "match", manifest.objective
    )
    return (
        definition,
        {
            "match": WorkflowTool(
                "match",
                match,
                external_effect=bindings.get("external_effect", True),
                durable=durable,
            )
        },
        MatchingCodec(),
    )

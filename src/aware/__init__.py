"""AWARE: Agentic Workflow Automation, Recovery & Evaluation.

Local workflows with explicit action policy and reproducible evaluation.
"""

from aware.contracts import (
    AgentDriver,
    Branch,
    RunResult,
    Step,
    Subworkflow,
    WorkflowDefinition,
    WorkflowTool,
)
from aware.evaluation import ranking_metrics
from aware.matching import MatchingWorkflow, index_records
from aware.matching.model_api import ModelAPI, model_workflow
from aware.policies import ActionPolicy
from aware.runtime import WorkflowRunner
from aware.storage import (
    BenchmarkStore,
    CampaignRecord,
    CaseReservation,
    JsonCodec,
    RunEvent,
    RunRecord,
    RunStore,
    SQLiteBenchmarkStore,
    SQLiteRunStore,
    WorkflowCodec,
)

__all__ = [
    "ActionPolicy",
    "AgentDriver",
    "BenchmarkStore",
    "Branch",
    "CampaignRecord",
    "CaseReservation",
    "JsonCodec",
    "MatchingWorkflow",
    "ModelAPI",
    "RunEvent",
    "RunRecord",
    "RunResult",
    "RunStore",
    "SQLiteBenchmarkStore",
    "SQLiteRunStore",
    "Step",
    "Subworkflow",
    "WorkflowCodec",
    "WorkflowDefinition",
    "WorkflowRunner",
    "WorkflowTool",
    "index_records",
    "model_workflow",
    "ranking_metrics",
]

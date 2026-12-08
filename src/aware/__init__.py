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
    "BenchmarkStore",
    "CampaignRecord",
    "CaseReservation",
    "RunEvent",
    "RunRecord",
    "RunStore",
    "SQLiteBenchmarkStore",
    "WorkflowCodec",
    "ActionPolicy",
    "AgentDriver",
    "JsonCodec",
    "RunResult",
    "SQLiteRunStore",
    "Branch",
    "Subworkflow",
    "Step",
    "WorkflowDefinition",
    "WorkflowRunner",
    "WorkflowTool",
]

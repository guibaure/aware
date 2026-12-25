"""Types that describe a workflow, its tools and the result of a run."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Generic, Protocol, TypeVar

from aware.execution import Session
from aware.objectives import Acceptance, ObjectiveSpec

State = TypeVar("State")
StateContra = TypeVar("StateContra", contravariant=True)


@dataclass(frozen=True)
class Step:
    """One tool to run, and the step that follows it.

    Attributes:
        name: Step name, unique within its workflow.
        tool: Name of the tool to run.
        next_step: Name of the next step. None leaves the workflow: the run ends, or
            continues after the enclosing subworkflow.
    """

    name: str
    tool: str
    next_step: str | None = None


@dataclass(frozen=True)
class Branch(Generic[State]):
    """A choice between steps, made from the current state.

    Attributes:
        name: Step name, unique within its workflow.
        choose: Returns one of the targets, or None to leave the workflow.
        targets: Names of the steps that `choose` may return.
    """

    name: str
    choose: Callable[[State], str | None]
    targets: tuple[str, ...]


@dataclass(frozen=True)
class Subworkflow(Generic[State]):
    """A workflow nested as one step of another.

    Attributes:
        name: Step name, unique within its workflow. It prefixes the names of the nested
            steps, as in `name/step`.
        definition: The nested workflow.
        next_step: Name of the step to run after the nested workflow. None leaves the
            enclosing workflow.
    """

    name: str
    definition: WorkflowDefinition[State]
    next_step: str | None = None


@dataclass(frozen=True)
class WorkflowDefinition(Generic[State]):
    """A declarative workflow: its steps and the one to start with.

    Attributes:
        identity: Name and version of the workflow. Only a runner with the same identity can
            resume a run.
        steps: The steps. Their order does not matter.
        start: Name of the first step.
        objective: What the workflow must achieve. Its steps inherit it. Change the identity
            of the workflow with it.

    Raises:
        ValueError: If the identity is empty, a step name is empty or repeated, or a
            transition leads to an unknown step.
        TypeError: If a step is not a Step, a Branch or a Subworkflow, or if the objective is
            not an ObjectiveSpec.
    """

    identity: str
    steps: tuple[Step | Branch[State] | Subworkflow[State], ...]
    start: str
    objective: ObjectiveSpec

    def __post_init__(self) -> None:
        if not isinstance(self.objective, ObjectiveSpec):
            raise TypeError("workflow requires an objective")
        by_name = {step.name: step for step in self.steps}
        if not self.identity or len(by_name) != len(self.steps) or self.start not in by_name:
            raise ValueError("workflow requires an identity, unique steps, and a valid start")
        for step in self.steps:
            if not step.name:
                raise ValueError("workflow contains an invalid step name")
            if isinstance(step, Branch):
                if not callable(step.choose) or len(set(step.targets)) != len(step.targets):
                    raise ValueError("branch requires a selector and unique targets")
                targets = step.targets
            elif isinstance(step, (Step, Subworkflow)):
                if isinstance(step, Step) and not step.tool:
                    raise ValueError("workflow contains an invalid tool")
                targets = () if step.next_step is None else (step.next_step,)
            else:
                raise TypeError("workflow steps must be Step, Branch, or Subworkflow")
            if any(target not in by_name for target in targets):
                raise ValueError("workflow contains an invalid transition")


class AgentDriver(Protocol[StateContra]):
    """Chooses each tool from the current state, in place of a declared workflow.

    Attributes:
        identity: Name and version of the driver. Only a runner with the same identity can
            resume a run.
        objective: What the driver must achieve. Change the identity of the driver with it.
    """

    identity: str
    objective: ObjectiveSpec

    def choose(self, state: StateContra, tools: tuple[str, ...]) -> str | None:
        """Return the name of the next tool, or None to complete the run.

        Args:
            state: The current state.
            tools: Names of the available tools.
        """
        ...


@dataclass(frozen=True)
class WorkflowTool(Generic[State]):
    """A function that a workflow can run.

    Attributes:
        name: Tool name. It must equal the key under which the tool is registered.
        run: Takes the state and an idempotency key, and returns the new state. A retry
            receives the same key.
        external_effect: Whether the tool acts outside the run, for example by sending a
            message. Such a tool is forbidden unless a policy allows it, and a failure
            leaves the run "uncertain" rather than "failed".
        durable: Replaces `run` when the runner has a session, which it receives. The function
            then divides its work into operations of that session.
    """

    name: str
    run: Callable[[State, str], State]
    external_effect: bool = False
    durable: Callable[[State, str, Session], State] | None = None


@dataclass(frozen=True)
class RunResult(Generic[State]):
    """The state of a run when the runner stopped.

    Attributes:
        run_id: Identifier with which to resume the run.
        status: "completed", "failed", "awaiting_approval", "rejected", "forbidden",
            "uncertain", "limit_reached", "waiting_children" or "waiting_operation".
        state: The last saved state.
        step_count: Number of tools completed and branches evaluated.
        pending_tool: Tool that waits for an answer, or that failed.
        error: Reason why the run stopped, or an empty string.
        trace: The recorded events, oldest first.
        acceptance: Whether the state achieves the objective, once the status is "completed".
        nested: The same for each subworkflow, by qualified step name. All are judged on the
            final state. The verdict on a skipped subworkflow is "indeterminate".
    """

    run_id: str
    status: str
    state: State
    step_count: int
    pending_tool: str | None = None
    error: str = ""
    trace: tuple[Mapping[str, object], ...] = ()
    acceptance: Acceptance = field(default_factory=Acceptance)
    nested: Mapping[str, Acceptance] = field(default_factory=dict)

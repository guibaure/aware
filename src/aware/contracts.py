from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar

State = TypeVar("State")
StateContra = TypeVar("StateContra", contravariant=True)


@dataclass(frozen=True)
class Step:
    name: str
    tool: str
    next_step: str | None = None


@dataclass(frozen=True)
class Branch(Generic[State]):
    name: str
    choose: Callable[[State], str | None]
    targets: tuple[str, ...]


@dataclass(frozen=True)
class Subworkflow(Generic[State]):
    name: str
    definition: WorkflowDefinition[State]
    next_step: str | None = None


@dataclass(frozen=True)
class WorkflowDefinition(Generic[State]):
    identity: str
    steps: tuple[Step | Branch[State] | Subworkflow[State], ...]
    start: str

    def __post_init__(self) -> None:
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
    identity: str

    def choose(self, state: StateContra, tools: tuple[str, ...]) -> str | None: ...


@dataclass(frozen=True)
class WorkflowTool(Generic[State]):
    name: str
    run: Callable[[State, str], State]
    external_effect: bool = False


@dataclass(frozen=True)
class RunResult(Generic[State]):
    run_id: str
    status: str
    state: State
    step_count: int
    pending_tool: str | None = None
    error: str = ""
    trace: tuple[Mapping[str, object], ...] = ()

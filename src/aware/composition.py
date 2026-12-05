"""Compile declarative workflows into one graph with qualified step names."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, replace
from typing import Generic, cast

from aware.contracts import Branch, State, Step, Subworkflow, WorkflowDefinition


@dataclass(frozen=True)
class CompiledBranch(Generic[State]):
    name: str
    choose: Callable[[State], str | None]
    targets: Mapping[str, str]
    exit_step: str | None


@dataclass(frozen=True)
class CompiledWorkflow(Generic[State]):
    start: str
    steps: tuple[Step | CompiledBranch[State], ...]


def compile_workflow(
    definition: WorkflowDefinition[State], tools: Collection[str]
) -> CompiledWorkflow[State]:
    names: set[str] = set()
    entries: dict[str, str] = {}
    steps: list[Step | CompiledBranch[State]] = []

    def expand(
        workflow: WorkflowDefinition[State],
        prefix: str,
        exit_step: str | None,
        ancestors: tuple[int, ...],
    ) -> None:
        if id(workflow) in ancestors:
            raise ValueError("recursive subworkflow inclusion")
        workflow.__post_init__()
        ancestors = (*ancestors, id(workflow))
        for step in workflow.steps:
            name = prefix + step.name
            if name in names:
                raise ValueError(f"compiled step name collision: {name!r}")
            names.add(name)
        for step in workflow.steps:
            name = prefix + step.name
            if isinstance(step, Branch):
                steps.append(
                    CompiledBranch(
                        name,
                        step.choose,
                        {target: prefix + target for target in step.targets},
                        exit_step,
                    )
                )
                continue
            next_step = prefix + step.next_step if step.next_step is not None else exit_step
            if isinstance(step, Subworkflow):
                entries[name] = name + "/" + step.definition.start
                expand(step.definition, name + "/", next_step, ancestors)
            else:
                if step.tool not in tools:
                    raise ValueError(f"unknown declarative tool {step.tool!r} at {name!r}")
                steps.append(Step(name, step.tool, next_step))

    expand(definition, "", None, ())

    def destination(name: str | None) -> str | None:
        while name in entries:
            name = entries[name]
        return name

    def required(name: str) -> str:
        return cast(str, destination(name))

    compiled = tuple(
        replace(step, next_step=destination(step.next_step))
        if isinstance(step, Step)
        else replace(
            step,
            targets={key: required(value) for key, value in step.targets.items()},
            exit_step=destination(step.exit_step),
        )
        for step in steps
    )
    return CompiledWorkflow(required(definition.start), compiled)

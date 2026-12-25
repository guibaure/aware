"""Compile declarative workflows into one graph with qualified step names."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, replace
from typing import Generic, cast

from aware.contracts import Branch, State, Step, Subworkflow, WorkflowDefinition
from aware.objectives import ObjectiveSpec


@dataclass(frozen=True)
class CompiledBranch(Generic[State]):
    """A branch whose targets are qualified step names.

    Attributes:
        name: Qualified name of the branch.
        choose: Returns one of the declared targets, or None to leave the workflow.
        targets: Qualified name of the step to which each declared target leads.
        exit_step: Step to run when `choose` returns None. None ends the run.
    """

    name: str
    choose: Callable[[State], str | None]
    targets: Mapping[str, str]
    exit_step: str | None


@dataclass(frozen=True)
class CompiledWorkflow(Generic[State]):
    """One flat graph, without subworkflows.

    Attributes:
        start: Qualified name of the first step.
        steps: Every step and branch, with qualified transitions.
        objectives: The objective that each step or branch inherits, by qualified name.
        nested: The objective of each subworkflow, by qualified name.
    """

    start: str
    steps: tuple[Step | CompiledBranch[State], ...]
    objectives: Mapping[str, ObjectiveSpec]
    nested: Mapping[str, ObjectiveSpec]


def compile_workflow(
    definition: WorkflowDefinition[State], tools: Collection[str]
) -> CompiledWorkflow[State]:
    """Expand the subworkflows of a definition into one graph.

    Args:
        definition: The workflow to compile.
        tools: Names of the available tools.

    Returns:
        The graph. A step of a subworkflow is named `subworkflow/step`.

    Raises:
        ValueError: If a workflow contains itself, two steps get the same qualified name,
            or a step uses an unknown tool.
    """
    names: set[str] = set()
    entries: dict[str, str] = {}
    steps: list[Step | CompiledBranch[State]] = []
    objectives: dict[str, ObjectiveSpec] = {}
    nested: dict[str, ObjectiveSpec] = {}

    def expand(
        workflow: WorkflowDefinition[State],
        objective: ObjectiveSpec,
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
            if not isinstance(step, Subworkflow):
                objectives[name] = objective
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
                nested[name] = step.definition.objective.within(objective)
                expand(step.definition, nested[name], name + "/", next_step, ancestors)
            else:
                if step.tool not in tools:
                    raise ValueError(f"unknown declarative tool {step.tool!r} at {name!r}")
                steps.append(Step(name, step.tool, next_step))

    expand(definition, definition.objective, "", None, ())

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
    return CompiledWorkflow(required(definition.start), compiled, objectives, nested)

"""What a run must achieve, what it observed and why it chose its next action."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

Rules = Mapping[str, Callable[..., Any]]
"""Evaluators, constraints and preferences of an application, by versioned name."""


@dataclass(frozen=True)
class ObjectiveSpec:
    """The purpose of a workflow or of an agent, and how to tell whether it is achieved.

    The names of evaluators, constraints and preferences refer to `Rules`.

    Attributes:
        identity: Versioned name. Change it with the meaning of the objective.
        criteria: Mandatory criteria, each with the evaluator that establishes it.
        diagnostics: Informative criteria, each with its evaluator. They never block acceptance.
        constraints: Rules that every action must respect. Children inherit them.
        preferences: Rules that rank the remaining actions, most important first.
        parent: Identity of the objective that this one contributes to.

    Raises:
        ValueError: If a name is empty, or if no criterion is mandatory.
    """

    identity: str
    criteria: Mapping[str, str]
    diagnostics: Mapping[str, str] = field(default_factory=dict)
    constraints: tuple[str, ...] = ()
    preferences: tuple[str, ...] = ()
    parent: str | None = None

    def __post_init__(self) -> None:
        for name, kind in (
            ("criteria", dict),
            ("diagnostics", dict),
            ("constraints", tuple),
            ("preferences", tuple),
        ):
            object.__setattr__(self, name, kind(getattr(self, name)))
        names = (
            self.identity,
            *self.criteria,
            *self.criteria.values(),
            *self.diagnostics,
            *self.diagnostics.values(),
            *self.constraints,
            *self.preferences,
            *(() if self.parent is None else (self.parent,)),
        )
        if any(not isinstance(name, str) or not name.strip() for name in names):
            raise ValueError("An objective requires non-empty names")
        if not self.criteria or self.criteria.keys() & self.diagnostics.keys():
            raise ValueError(
                "An objective requires a mandatory criterion, distinct from diagnostics"
            )

    def require(self, rules: Rules) -> None:
        """Check that the application provides every rule, before anything runs.

        Raises:
            ValueError: If a rule is missing, or if the names were changed and aren't valid.
        """
        self.__post_init__()
        needed = {
            *self.criteria.values(),
            *self.diagnostics.values(),
            *self.constraints,
            *self.preferences,
        }
        if missing := sorted(needed - rules.keys()):
            raise ValueError(f"Objective {self.identity} needs unknown rules: {', '.join(missing)}")

    def within(self, parent: "ObjectiveSpec") -> "ObjectiveSpec":
        """Return this objective with the constraints of the one that it contributes to."""
        return replace(
            self,
            constraints=tuple(dict.fromkeys((*parent.constraints, *self.constraints))),
            parent=self.parent or parent.identity,
        )

    def extends(self, declared: "ObjectiveSpec") -> bool:
        """Whether this is the declared objective, or what it became `within` a parent."""
        original = replace(self, constraints=declared.constraints, parent=declared.parent)
        return declared == original and set(declared.constraints) <= set(self.constraints)


@dataclass(frozen=True)
class Observation:
    """A saved result, qualified by the application. It proves neither its truth nor access to it.

    Attributes:
        identity: Digest of the other fields.
        kind: Versioned type that the application defines, such as "critic-objection-v1".
        subject: What the observation is about.
        artifact: The result, as JSON or as the fields of an `ArtifactRef`.
        run: The run that produced it.
        source: The operation or the direct child of that run that produced it.
        assessment: The judgement of an evaluator or of a person. None if nobody assessed it.
        limits: What the observation does not establish.
    """

    identity: str
    kind: str
    subject: str
    artifact: Any
    run: str
    source: str
    assessment: str | None = None
    limits: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "limits", tuple(self.limits))


@dataclass(frozen=True)
class Acceptance:
    """Whether an objective is achieved, whatever the technical status of its run.

    Attributes:
        verdict: "satisfied" if every mandatory criterion is, "not_satisfied" if at least one
            is not, and "indeterminate" otherwise.
        criteria: The result of each mandatory criterion, with the same three values.
        diagnostics: The result of each informative criterion.
        errors: Why an evaluator gave no result, by criterion.
    """

    verdict: str = "indeterminate"
    criteria: Mapping[str, str] = field(default_factory=dict)
    diagnostics: Mapping[str, str] = field(default_factory=dict)
    errors: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class DecisionContext:
    """What a run knows and may still spend when it chooses its next action.

    Attributes:
        run: The run that decides.
        objective: Its objective.
        observations: The observations that it may read.
        manifest: Digest of its manifest, which fixes every version.
        capabilities: What its operations may use.
        allocated: Largest number of model calls.
        used: Calls sent by the run, its closed children and the runs linked to it.
        reserved: Calls promised to open children or to a decided operation.
        uncertain: Operations sent without a known outcome, as run, location and attempt. An
            authorised retry that succeeds settles its operation. The lost call stays in `used`.
        deadline: Time after which no action may use a resource, in seconds since the epoch.
        time: When the context was read.
    """

    run: str
    objective: ObjectiveSpec
    observations: tuple[Observation, ...]
    manifest: str
    capabilities: tuple[str, ...]
    allocated: int
    used: int
    reserved: int
    uncertain: tuple[tuple[str, str, str], ...]
    deadline: float | None
    time: float

    @property
    def left(self) -> int:
        """Model calls that an action can still reserve."""
        return max(0, self.allocated - self.used - self.reserved)

    @property
    def late(self) -> bool:
        """Whether the deadline has passed."""
        return self.deadline is not None and self.time >= self.deadline

    def same(self, other: "DecisionContext") -> bool:
        """Whether both contexts allow the same decisions."""
        return self.late == other.late and replace(self, time=other.time) == other


@dataclass(frozen=True)
class DecisionRecord:
    """A saved decision.

    Attributes:
        location: Stable name of the decision, including its occurrence in a loop.
        policy: Versioned name of the policy that proposed the actions.
        action: The chosen action.
        reason: Why the policy proposed it.
        evidence: Identities of the observations that support it.
        reserved: The location of the operation, or the child runs, reserved with the decision.
        waiting: Whether the run decides again once its context has changed.
        refused: The inadmissible actions, each with the rule that it breaks.
        context: What the run knew.
    """

    location: str
    policy: str
    action: str
    reason: str
    evidence: tuple[str, ...]
    reserved: tuple[str, ...]
    waiting: bool
    refused: Mapping[str, str]
    context: DecisionContext


def unassessed(objective: ObjectiveSpec) -> Acceptance:
    """Return the acceptance of a run that has no final output yet."""
    return Acceptance(criteria=dict.fromkeys(objective.criteria, "indeterminate"))


def assess(
    objective: ObjectiveSpec, output: Any, observations: tuple[Observation, ...], rules: Rules
) -> Acceptance:
    """Judge a saved output, without running anything again.

    An evaluator receives the output and the observations. It returns True, False, or None if it
    can't tell. If it raises, its criterion stays indeterminate, because the output is saved and
    can be judged again.
    """
    errors: dict[str, str] = {}

    def judge(criteria: Mapping[str, str]) -> dict[str, str]:
        results = dict.fromkeys(criteria, "indeterminate")
        for name, evaluator in criteria.items():
            try:
                value = rules[evaluator](output, observations)
                if value is not None and not isinstance(value, bool):
                    raise TypeError("Expected True, False or None")
            except Exception as error:
                errors[name] = f"{type(error).__name__}: {error}"
            else:
                if value is not None:
                    results[name] = "satisfied" if value else "not_satisfied"
        return results

    criteria = judge(objective.criteria)
    results = set(criteria.values())
    verdict = (
        "not_satisfied"
        if "not_satisfied" in results
        else "satisfied"
        if results == {"satisfied"}
        else "indeterminate"
    )
    return Acceptance(verdict, criteria, judge(objective.diagnostics), errors)

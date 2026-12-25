"""Persist isolated children, explicit grants and ordered joins."""

import json
import sqlite3
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any

from aware.config import DEFAULTS
from aware.contracts import WorkflowTool
from aware.execution import (
    INHERITED,
    ExecutionManifest,
    OperationContext,
    OperationResult,
    PendingOperation,
    Session,
    budget,
    digest,
    encode,
    own_observations,
)
from aware.objectives import Acceptance, ObjectiveSpec, unassessed


@dataclass(frozen=True)
class BudgetGrant:
    """Maximum physical model calls available to one child."""

    calls: int


Contracts = Mapping[str, Callable[[Any], Any]]
# What a child receives without being told. The application passes anything else as an input.
SHARED = (*DEFAULTS, "deadline")


@dataclass(frozen=True)
class DelegationSpec:
    """Versioned role and explicitly disclosed context.

    Attributes:
        target: Versioned name of the child's role or definition.
        inputs: The only context that the child receives. It inherits the execution options of its
            parent and its deadline, but no other setting.
        capabilities: What its operations may use: "model", "local" or both.
        budget: The calls reserved for it.
        objective: What it must achieve. It inherits the constraints of its parent.
        output_contract: Versioned name of the validator that its output must pass. "json-v1"
            accepts any JSON value.
    """

    target: str
    inputs: Any
    capabilities: tuple[str, ...]
    budget: BudgetGrant
    objective: ObjectiveSpec
    output_contract: str = "json-v1"


@dataclass(frozen=True)
class ChildResult:
    """A proposal and its provenance.

    Attributes:
        run_id: The child run.
        status: "completed", "failed" or "cancelled".
        output: The proposal, or None.
        diagnostic: Why the child failed.
        observations: Identities of its observations. `Session.observations` returns them to
            its parent.
        acceptance: Whether the output achieves the objective of the child.
    """

    run_id: str
    status: str
    output: Any
    diagnostic: str = ""
    observations: tuple[str, ...] = ()
    acceptance: Acceptance = field(default_factory=Acceptance)

    @classmethod
    def decode(cls, saved: str) -> "ChildResult":
        """Read the result of a closed child."""
        fields = json.loads(saved)
        return cls(
            **{
                **fields,
                "observations": tuple(fields.get("observations", ())),
                "acceptance": Acceptance(**fields.get("acceptance", {})),
            }
        )


@dataclass(frozen=True)
class JoinResult:
    """Children in declaration order."""

    children: tuple[ChildResult, ...]

    @property
    def observations(self) -> tuple[str, ...]:
        """Identities of the observations of every child."""
        return tuple(identity for child in self.children for identity in child.observations)


@dataclass(frozen=True)
class ResolutionResult:
    """Explicit assessment of proposals.

    Attributes:
        retained: The accepted child runs.
        disputed: The contested ones, each with its `run_id` and the evidence against it.
        justification: Why the proposals were divided this way.
        decision: Location of the saved decision that it applies, if any.
        contradictions: Identities of the observations that it leaves unresolved.
    """

    retained: tuple[str, ...]
    disputed: tuple[Any, ...]
    justification: str
    decision: str = ""
    contradictions: tuple[str, ...] = ()


def delegate(parent: Session, group: str, specs: tuple[DelegationSpec, ...]) -> tuple[str, ...]:
    """Reserve calls and publish child manifests together.

    Raises:
        ValueError: If a specification is unusable, for example because its objective needs an
            unknown rule, or if the group was delegated differently.
        RuntimeError: If the parent has too few calls left.
    """
    children = prepare(parent, group, specs)
    ids = tuple(children)
    with parent.journal.transaction() as db:
        rows = db.execute(
            "select child,manifest from links join runs on child=id "
            "where parent=? and name=? order by position",
            (parent.key, group),
        ).fetchall()
        if rows:
            if [(key, _grant(old)) for key, old in rows] != [
                (key, _grant(new)) for key, new in children.items()
            ]:
                raise ValueError("Delegation changed")
            return ids
    with parent.change(group, "waiting_children") as db:
        if sum(budget(db, parent.key)) + calls(specs) > parent.settings["max_model_calls"]:
            raise RuntimeError("Insufficient grant")
        reserve(db, parent, group, specs, children)
    return ids


def calls(specs: tuple[DelegationSpec, ...]) -> int:
    """Count the calls that a group would reserve."""
    return sum(spec.budget.calls for spec in specs)


def prepare(parent: Session, group: str, specs: tuple[DelegationSpec, ...]) -> dict[str, str]:
    """Validate a group, and return the manifest of each child by its identifier."""
    config = parent.settings
    if not group.strip() or not specs or config["max_depth"] < 1:
        raise ValueError("Invalid delegation depth or group")
    manifests = []
    for spec in specs:
        if (
            not spec.target.strip()
            or not spec.output_contract.strip()
            or type(spec.budget.calls) is not int
            or spec.budget.calls < 0
            or not set(spec.capabilities) <= set(config.get("capabilities", ["model", "local"]))
        ):
            raise ValueError("Invalid grant")
        spec.objective.require(parent.journal.rules)
        settings = {
            **{k: v for k, v in config.items() if k in SHARED},
            "max_model_calls": spec.budget.calls,
            "max_depth": config["max_depth"] - 1,
            "capabilities": spec.capabilities,
            "context": spec.inputs,
            "output_contract": spec.output_contract,
        }
        objective = spec.objective.within(parent.objective)
        manifests.append(encode(asdict(ExecutionManifest(spec.target, settings, {}, objective))))
    return {digest([parent.key, group, i]): saved for i, saved in enumerate(manifests)}


def reserve(
    db: sqlite3.Connection,
    parent: Session,
    group: str,
    specs: tuple[DelegationSpec, ...],
    children: Mapping[str, str],
) -> None:
    """Create a prepared group inside the transaction of the caller, who checks the budget."""
    for position, (spec, (key, manifest)) in enumerate(zip(specs, children.items(), strict=True)):
        db.execute("insert into runs values(?,?,0,0,0,NULL,NULL)", (key, manifest))
        db.execute(
            "insert into links values(?,?,?,?,?,NULL)",
            (parent.key, group, position, key, spec.budget.calls),
        )


def _grant(manifest: str) -> str:
    """Keep what a delegation fixes, without the policies that a parent can still change."""
    doc = json.loads(manifest)
    settings = {k: v for k, v in doc["settings"].items() if k not in INHERITED}
    return encode([doc["definition"], settings, doc["objective"]])


def child_session(parent: Session, key: str) -> Session:
    """Open only a direct child with its recorded context.

    Raises:
        PermissionError: If the run isn't a direct child.
        StaleDecisionError: If a constraint of the parent now refuses the decision that created
            the group, and no child of the group has started.
        RuntimeError: If the parent session is stale.
    """
    from aware.decisions import recheck

    with parent.journal.transaction() as db:
        row = db.execute(
            "select manifest from links join runs on child=id where parent=? and child=?",
            (parent.key, key),
        ).fetchone()
        if not row:
            raise PermissionError
        if not db.execute(
            "select 1 from runs where id=? and generation=?", (parent.key, parent.generation)
        ).fetchone():
            raise RuntimeError("Stale owner")
        recheck(parent, key)
        return parent.journal.open(key, ExecutionManifest.decode(row[0]))


def finish(child: Session, output: Any, contracts: Contracts | None = None) -> None:
    """Publish an output that respects its contract, and return the unused calls.

    Args:
        child: The run to close.
        output: Its proposal.
        contracts: Validators by contract name. Each returns the output to publish, or raises.

    Raises:
        ValueError: If the child's contract isn't registered, or its validator refuses the
            output. The child then stays open.
    """
    validate = _validator(child.settings.get("output_contract", "json-v1"), contracts)
    _close(child, "completed", validate(output), "", child.assess)


def _validator(name: str, contracts: Contracts | None) -> Callable[[Any], Any]:
    registered = {"json-v1": lambda value: value, **(contracts or {})}
    if name not in registered:
        raise ValueError(f"Unregistered output contract: {name}")
    return registered[name]


def fail(child: Session, diagnostic: str) -> None:
    """Close a child that can't produce its output, so that its parent can continue.

    The calls already made stay charged, including those whose outcome is unknown.
    """
    if not diagnostic.strip():
        raise ValueError("Missing diagnostic")
    _close(child, "failed", None, diagnostic, lambda _: unassessed(child.objective))


def _close(
    child: Session, status: str, output: Any, diagnostic: str, judge: Callable[[Any], Acceptance]
) -> None:
    with child.journal.transaction() as db:
        row = db.execute("select result from links where child=?", (child.key,)).fetchone()
        if not row:
            raise ValueError("Not a child")
        if row[0] is not None:
            saved = ChildResult.decode(row[0])
            if encode([saved.status, saved.output, saved.diagnostic]) == encode(
                [status, output, diagnostic]
            ):
                return
        with child.change("finish", "child_result"):
            if status == "completed" and child.pending(db):
                raise RuntimeError("Pending operation")
            if db.execute(
                "select 1 from links where parent=? and result is null", (child.key,)
            ).fetchone():
                raise RuntimeError("Pending children")
            observed = tuple(own_observations(db, child.key))
            result = ChildResult(child.key, status, output, diagnostic, observed, judge(output))
            db.execute(
                "update links set result=?,grant_calls=(select calls from runs where id=?) + "
                "(select coalesce(sum(grant_calls),0) from links where parent=?) "
                "where child=?",
                (encode(asdict(result)), child.key, child.key, child.key),
            )


def join(parent: Session, group: str) -> JoinResult | None:
    """Return immediately when any result is still outstanding."""
    with parent.journal.transaction() as db:
        rows = db.execute(
            "select result from links where parent=? and name=? order by position",
            (parent.key, group),
        ).fetchall()
    if not rows:
        raise KeyError(group)
    if any(row[0] is None for row in rows):
        return None
    return JoinResult(tuple(ChildResult.decode(row[0]) for row in rows))


def settle(
    session: Session,
    location: str,
    joined: JoinResult,
    resolver: Callable[[JoinResult], ResolutionResult | None],
) -> ResolutionResult:
    """Record once how the proposals of a group were resolved.

    Args:
        session: The parent run.
        location: Stable name of this resolution.
        joined: The group. For an arbiter, delegate its opinion first and read it in `resolver`.
        resolver: Returns the resolution, or None to wait for the application. Supply its
            decision to `Session.reconcile`, as the JSON form of a `ResolutionResult`.

    Raises:
        OperationPendingError: If the application hasn't decided yet.
        ValueError: If a proposal is missing, repeated or unknown, if it is disputed without
            evidence, if nothing justifies the resolution, or if it names an unknown decision or
            observation.
    """
    children = sorted(child.run_id for child in joined.children)
    completed = {child.run_id for child in joined.children if child.status == "completed"}

    def execute(op: OperationContext) -> OperationResult | PendingOperation:
        result = resolver(joined)
        return (
            PendingOperation(op.attempt) if result is None else OperationResult(asdict(result), {})
        )

    def validate(raw: Any) -> Any:
        named = [*raw["retained"], *(item["run_id"] for item in raw["disputed"])]
        if sorted(named) != children or not raw["justification"].strip():
            raise ValueError("Retain or dispute each proposal once, with a justification")
        if not all(item.get("evidence") for item in raw["disputed"]):
            raise ValueError("Give the evidence against each disputed proposal")
        if not completed.issuperset(raw["retained"]):
            raise ValueError("Cannot retain a child without a proposal")
        resolution = asdict(ResolutionResult(**raw))
        known = {item.identity for item in session.observations()}
        with session.journal.transaction() as db:
            if not known.issuperset(resolution["contradictions"]) or (
                resolution["decision"]
                and not db.execute(
                    "select 1 from decisions where run=? and location=?",
                    (session.key, resolution["decision"]),
                ).fetchone()
            ):
                raise ValueError("Unknown decision or observation")
        return resolution

    saved = session.perform(location, asdict(joined), execute, validate)
    return ResolutionResult(
        tuple(saved["retained"]),
        tuple(saved["disputed"]),
        saved["justification"],
        saved["decision"],
        tuple(saved["contradictions"]),
    )


class ChildFailedError(RuntimeError):
    """Raise it in a scheduled child to publish a failure instead of interrupting the group."""


def schedule(
    parent: Session,
    group: str,
    specs: tuple[DelegationSpec, ...],
    run: Callable[[Session], Any] | Mapping[str, Callable[[Session], Any]],
    contracts: Contracts | None = None,
) -> JoinResult:
    """Run outstanding children under the parent's concurrency limit.

    A `ChildFailedError` closes its child as failed. Any other exception, including an output
    that breaks its contract, interrupts the group, and the next call continues with the
    unfinished children.

    Args:
        parent: The run that delegates.
        group: Stable name of this group.
        specs: One specification per child.
        run: Runs a child, or one function per target when the children have different roles.
        contracts: Validators by contract name.

    Raises:
        ValueError: If a target or an output contract isn't registered. Nothing is reserved.
        StaleDecisionError: If a constraint of the parent now refuses the decision that created
            the group, and no child of the group has started.
    """
    from aware.decisions import recheck

    runners = run if isinstance(run, Mapping) else {spec.target: run for spec in specs}
    for spec in specs:  # Before the children spend anything.
        _validator(spec.output_contract, contracts)
        if spec.target not in runners:
            raise ValueError(f"Unregistered target: {spec.target}")
    keys = delegate(parent, group, specs)
    targets = dict(zip(keys, (runners[spec.target] for spec in specs), strict=True))

    def dispatch(key: str) -> None:
        with parent.journal.transaction() as db:
            row = db.execute(
                "select runs.manifest, links.result from links join runs on child=id "
                "where child=? and parent=?",
                (key, parent.key),
            ).fetchone()
            if row[1] is not None:
                return
            if not db.execute(
                "select 1 from runs where id=? and generation=? and revision=?",
                (parent.key, parent.generation, parent.revision),
            ).fetchone():
                raise RuntimeError("Stale owner")
            if db.execute(
                "select 1 from events where run in (?,?) and kind='cancelled'", (parent.key, key)
            ).fetchone():
                raise RuntimeError("Run cancelled")
            recheck(parent, key)
            generation, revision = db.execute(
                "update runs set generation=generation+1 where id=? returning generation,revision",
                (key,),
            ).fetchone()
            child = Session(
                parent.journal,
                key,
                generation,
                revision,
                json.loads(row[0])["settings"],
                parent.retry_pending,
            )
        try:
            output = targets[key](child)
        except ChildFailedError as exc:
            fail(child, str(exc) or "Unspecified failure")
        else:
            finish(child, output, contracts)

    limit = min(len(keys), parent.settings.get("parallelism", 1))
    if limit == 1:
        for key in keys:
            dispatch(key)
    else:
        with ThreadPoolExecutor(limit) as pool:
            for _ in pool.map(dispatch, keys):
                pass
    result = join(parent, group)
    if result is None:
        raise RuntimeError("Missing child")
    return result


class WaitingChildrenError(RuntimeError):
    """Suspend a workflow while a group still has outstanding results."""


def _requires_session(state: Any, key: str) -> Any:
    raise ValueError("A delegation requires a session")


@dataclass(frozen=True)
class Delegate:
    """Create an isolated child group for this step occurrence."""

    specs: Callable[[Any], tuple[DelegationSpec, ...]]

    def tool(self, name: str) -> WorkflowTool[Any]:
        """Retain the group key alongside the parent's continuation."""

        def start(state: Any, key: str, session: Session) -> Any:
            delegate(session, key, self.specs(state))
            return {"group": key, "parent": state}

        return WorkflowTool(name, _requires_session, durable=start)


@dataclass(frozen=True)
class Join:
    """Yield the worker until an ordered group is ready for application resolution."""

    resolve: Callable[[Any, JoinResult], Any]

    def tool(self, name: str) -> WorkflowTool[Any]:
        """Consume a saved delegation without copying child conversations."""

        def collect(state: Any, key: str, session: Session) -> Any:
            result = join(session, state["group"])
            if result is None:
                raise WaitingChildrenError
            return self.resolve(state["parent"], result)

        return WorkflowTool(name, _requires_session, durable=collect)

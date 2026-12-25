"""Choose the next action of a run, and save the choice with what it reserves."""

import json
import sqlite3
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from typing import Any

from aware.agents import BudgetGrant, DelegationSpec, calls, prepare, reserve
from aware.execution import ExecutionManifest, Session, StaleDecisionError, encode
from aware.objectives import DecisionContext, DecisionRecord, ObjectiveSpec


@dataclass(frozen=True)
class Intent:
    """An operation to reserve. Run it with `Session.perform` and the same arguments.

    Attributes:
        location: Stable name of the operation.
        inputs: Its JSON inputs.
        model: Whether it counts against the model budget.
    """

    location: str
    inputs: Any
    model: bool = False


@dataclass(frozen=True)
class Group:
    """Children to reserve. Run them with `schedule`, or `delegate`, and the same arguments.

    Attributes:
        name: Stable name of the group.
        specs: Its children.
    """

    name: str
    specs: tuple[DelegationSpec, ...]


@dataclass(frozen=True)
class Action:
    """A next step that a policy proposes.

    Attributes:
        name: What to do, such as "ask_critic", "wait", "abstain" or "stop".
        reason: Why.
        evidence: Identities of the observations that support it.
        reserves: The work that it starts, if any.
        wait: Whether the run decides again once its context has changed.
    """

    name: str
    reason: str
    evidence: tuple[str, ...] = ()
    reserves: Intent | Group | None = None
    wait: bool = False


Policy = Callable[[DecisionContext], tuple[Action, ...]]


def decide(session: Session, location: str, policy: str, propose: Policy) -> DecisionRecord:
    """Choose an admissible action, and save it with its reservation.

    An action is admissible if its evidence is available to the run, if it respects the
    capabilities, the deadline and the limits, and if every constraint of the objective returns
    True for it. The preferences then rank the admissible actions, most important first. A
    constraint and a preference receive the context and the action, and a higher preference wins.
    The first proposal wins a tie.

    The decision, its reservation and its intent are saved in one transaction. If the context
    changed after `propose` read it, nothing is saved and `propose` receives the new context.

    A decision that is already saved is returned, except in two cases: it waits and the context
    has changed, or a constraint now refuses its work and none of it has started. That work is
    then withdrawn. An operation leaves its location free, and children are cancelled, so a new
    group needs another name.

    Args:
        session: The run that decides.
        location: Stable name of this decision, including its occurrence in a loop.
        policy: Versioned name of `propose`.
        propose: Returns the possible actions. It must only read its context. To consult a model,
            call `Session.perform` first and let `propose` read the saved reply, which is not
            requested again when the context changes.

    Returns:
        The decision. Its caller then carries out the action, outside any transaction.

    Raises:
        ValueError: If the decision was saved under another policy, or if a proposal is invalid.
        RuntimeError: If no action is admissible. Propose one that reserves nothing, such as
            waiting or stopping, to save that outcome.
    """
    if not location.strip() or not policy.strip():
        raise ValueError("A decision requires a location and a policy")
    session.objective.require(session.journal.rules)
    while True:
        context = session.context()
        saved = _saved(session, location)
        if saved:
            if saved[-1].policy != policy:
                raise ValueError("Decision policy changed")
            if saved[-1].waiting:
                if saved[-1].context.same(context):
                    return saved[-1]
            elif _withdraw(session, saved[-1], len(saved) - 1):
                context = session.context()
            else:
                return saved[-1]
        actions = propose(context)
        if len({action.name for action in actions}) != len(actions):
            raise ValueError("Actions require unique names")
        record = _commit(session, location, len(saved), policy, context, actions)
        if record:
            return record


def _commit(
    session: Session,
    location: str,
    occurrence: int,
    policy: str,
    context: DecisionContext,
    actions: tuple[Action, ...],
) -> DecisionRecord | None:
    """Save the best action, or return None if the context or the decision changed."""
    rules = session.journal.rules
    with session.journal.transaction() as db:
        current = session.context()
        (count,) = db.execute(
            "select count(*) from decisions where run=? and location=?", (session.key, location)
        ).fetchone()
        if count != occurrence or not current.same(context):
            return None
        refused = {}
        admissible = []
        for action in actions:
            if rule := _refusal(session, current, action):
                refused[action.name] = rule
            else:
                admissible.append(action)
        if not admissible:
            raise RuntimeError(f"No admissible action: {refused}")
        chosen = max(
            admissible,
            key=lambda action: tuple(
                rules[name](current, action) for name in session.objective.preferences
            ),
        )
        with session.change(location, "decided:" + chosen.name):
            work = chosen.reserves
            reserved: tuple[str, ...] = ()
            if isinstance(work, Intent):
                _reserve_operation(session, work)
                reserved = (work.location,)
            elif work:
                if db.execute(
                    "select 1 from links where parent=? and name=?", (session.key, work.name)
                ).fetchone():
                    raise ValueError("Group already exists")
                children = prepare(session, work.name, work.specs)
                reserve(db, session, work.name, work.specs, children)
                reserved = tuple(children)
            record = DecisionRecord(
                location,
                policy,
                chosen.name,
                chosen.reason,
                chosen.evidence,
                reserved,
                chosen.wait,
                refused,
                current,
            )
            # A child's manifest only keeps the objective that it has within its parent.
            declared = [asdict(s.objective) for s in work.specs] if isinstance(work, Group) else []
            db.execute(
                "insert into decisions values(?,?,?,?)",
                (
                    session.key,
                    location,
                    occurrence,
                    encode({**export(record), "objectives": declared}),
                ),
            )
    return record


def _refusal(session: Session, context: DecisionContext, action: Action) -> str | None:
    """Name the first rule that an action breaks."""
    work = action.reserves
    if not action.name.strip() or not action.reason.strip() or (work and action.wait):
        raise ValueError("An action requires a name and a reason, and can't both start and wait")
    if isinstance(work, Intent):
        needed, cost = {"model" if work.model else "local"}, int(work.model)
    else:
        specs = work.specs if work else ()
        needed = {capability for spec in specs for capability in spec.capabilities}
        cost = calls(specs)
    if not {item.identity for item in context.observations}.issuperset(action.evidence):
        return "evidence"
    if not needed <= set(context.capabilities):
        return "capabilities"
    if work and context.late:
        return "deadline"
    if cost and cost > context.left:
        return "budget"
    if isinstance(work, Intent) and _steps(session) >= session.settings["max_steps"]:
        return "steps"
    if isinstance(work, Group) and session.settings["max_depth"] < 1:
        return "depth"
    for name in session.objective.constraints:
        if session.journal.rules[name](context, action) is not True:
            return name
    return None


def recheck(session: Session, reserved: str) -> None:
    """Refuse to start decided work that a constraint no longer allows.

    Args:
        session: The run that decided.
        reserved: The location of the operation, or one of the child runs, that is about to start.

    Raises:
        StaleDecisionError: If the observations or the calls left now break a constraint.
    """
    with session.journal.transaction() as db:
        rows = db.execute(
            "select location from decisions where run=? and exists "
            "(select 1 from json_each(data,'$.reserved') where value=?) order by rowid",
            (session.key, reserved),
        ).fetchall()
        for (location,) in rows[-1:]:
            record = _saved(session, location)[-1]
            if rule := _broken(session, record):
                raise StaleDecisionError(f"{location}: {rule} now refuses {record.action}")


def _broken(session: Session, record: DecisionRecord) -> str | None:
    """Name the constraint that now refuses a decision whose work hasn't started."""
    with session.journal.transaction() as db:
        current = session.context()
        work = _unstarted(db, session, record)
        if work is None:
            return None
        cost = int(work.model) if isinstance(work, Intent) else calls(work.specs)
        # The decision was taken before its own reservation.
        context = replace(
            current, objective=record.context.objective, reserved=current.reserved - cost
        )
        action = Action(record.action, record.reason, record.evidence, work)
        context.objective.require(session.journal.rules)
        return next(
            (
                name
                for name in context.objective.constraints
                if session.journal.rules[name](context, action) is not True
            ),
            None,
        )


def _unstarted(
    db: sqlite3.Connection, session: Session, record: DecisionRecord
) -> Intent | Group | None:
    """Read back the work of a decision, or None if there is none or if it has started."""
    for name in record.reserved[:1]:
        operation = db.execute(
            "select input from operations where run=? and location=? and attempt is null",
            (session.key, name),
        ).fetchone()
        if operation:
            return Intent(name, *json.loads(operation[0]))
        rows = db.execute(
            "select name,grant_calls,manifest,generation,result from links join runs on child=id "
            "where parent=? and name=(select name from links where parent=? and child=?) "
            "order by position",
            (session.key, session.key, name),
        ).fetchall()
        if rows and not any(row[3] or row[4] for row in rows):
            (declared,) = db.execute(
                "select json_extract(data,'$.objectives') from decisions "
                "where run=? and location=? order by rowid desc",
                (session.key, record.location),
            ).fetchone()
            # A decision of an earlier version lacks them.
            objectives = json.loads(declared) if declared else [None] * len(rows)
            specs = (_spec(r[1], r[2], o) for r, o in zip(rows, objectives, strict=True))
            return Group(rows[0][0], tuple(specs))
    return None


def _spec(grant: int, manifest: str, objective: dict[str, Any] | None) -> DelegationSpec:
    child = ExecutionManifest.decode(manifest)
    return DelegationSpec(
        child.definition,
        child.settings["context"],
        tuple(child.settings["capabilities"]),
        BudgetGrant(grant),
        ObjectiveSpec(**objective) if objective else child.objective,
        child.settings["output_contract"],
    )


def _withdraw(session: Session, record: DecisionRecord, occurrence: int) -> bool:
    """Release the work of a decision if a constraint now refuses it. The decision is kept."""
    kind = f"withdrawn:{occurrence}"
    with session.journal.transaction() as db:
        if db.execute(
            "select 1 from events where run=? and location=? and kind=?",
            (session.key, record.location, kind),
        ).fetchone():
            return True  # The process stopped before the next decision.
        if not _broken(session, record):
            return False
        with session.change(record.location, kind):
            for name in record.reserved:
                if not db.execute(
                    "delete from operations where run=? and location=? and attempt is null",
                    (session.key, name),
                ).rowcount:
                    (revision,) = db.execute(
                        "select revision from runs where id=?", (name,)
                    ).fetchone()
                    session.journal.resume(name, revision).cancel()
    return True


def _steps(session: Session) -> int:
    with session.journal.transaction() as db:
        (count,) = db.execute(
            "select count(*) from operations where run=?", (session.key,)
        ).fetchone()
    return int(count)


def _reserve_operation(session: Session, intent: Intent) -> None:
    """Save what to run. `Session.perform` creates the attempt that it sends."""
    with session.journal.transaction() as db:
        if db.execute(
            "select 1 from operations where run=? and location=?", (session.key, intent.location)
        ).fetchone():
            raise ValueError("Operation already exists")
        db.execute(
            "insert into operations values(?,?,?,NULL,NULL,NULL)",
            (session.key, intent.location, encode([intent.inputs, intent.model])),
        )


def decision_history(session: Session) -> tuple[DecisionRecord, ...]:
    """Return every decision of a run, oldest first."""
    return _saved(session, None)


def _saved(session: Session, location: str | None) -> tuple[DecisionRecord, ...]:
    with session.journal.transaction() as db:
        rows = db.execute(
            "select data from decisions where run=? and location=coalesce(?,location) "
            "order by rowid",
            (session.key, location),
        ).fetchall()
        known = {item.identity: item for item in session.observations()}
    records = []
    for (data,) in rows:
        fields = json.loads(data)
        fields.pop("objectives", None)
        context = fields["context"]
        fields["context"] = DecisionContext(
            **{
                **context,
                "objective": ObjectiveSpec(**context["objective"]),
                "observations": tuple(known[identity] for identity in context["observations"]),
                "capabilities": tuple(context["capabilities"]),
                "uncertain": tuple(tuple(item) for item in context["uncertain"]),
            }
        )
        fields["evidence"] = tuple(fields["evidence"])
        fields["reserved"] = tuple(fields["reserved"])
        records.append(DecisionRecord(**fields))
    return tuple(records)


def export(record: DecisionRecord) -> dict[str, Any]:
    """Convert a decision to JSON fields. Its context refers to observations by identity."""
    fields = asdict(record)
    fields["context"]["observations"] = [item.identity for item in record.context.observations]
    return fields

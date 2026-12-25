"""Persist isolated children, explicit grants and ordered joins."""

import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any

from aware.contracts import WorkflowTool
from aware.execution import ExecutionManifest, Session, digest, encode


@dataclass(frozen=True)
class BudgetGrant:
    """Maximum physical model calls available to one child."""

    calls: int


@dataclass(frozen=True)
class DelegationSpec:
    """Versioned role and explicitly disclosed context."""

    target: str
    inputs: Any
    capabilities: tuple[str, ...]
    budget: BudgetGrant
    output_contract: str = "json-v1"


@dataclass(frozen=True)
class ChildResult:
    """A proposal and its provenance."""

    run_id: str
    status: str
    output: Any
    diagnostic: str = ""


@dataclass(frozen=True)
class JoinResult:
    """Children in declaration order."""

    children: tuple[ChildResult, ...]


@dataclass(frozen=True)
class ResolutionResult:
    """Explicit assessment of proposals."""

    retained: tuple[str, ...]
    disputed: tuple[Any, ...]
    justification: str


def delegate(parent: Session, group: str, specs: tuple[DelegationSpec, ...]) -> tuple[str, ...]:
    """Reserve calls and publish child manifests together."""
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
        settings = {
            **{k: v for k, v in config.items() if k not in ("context", "output_contract")},
            "max_model_calls": spec.budget.calls,
            "max_depth": config["max_depth"] - 1,
            "capabilities": spec.capabilities,
            "context": spec.inputs,
            "output_contract": spec.output_contract,
        }
        manifests.append(encode(vars(ExecutionManifest(spec.target, settings, {}))))
    ids = tuple(digest([parent.key, group, i]) for i in range(len(specs)))
    with parent.journal.transaction() as db:
        rows = db.execute(
            "select child,manifest from links join runs on child=id "
            "where parent=? and name=? order by position",
            (parent.key, group),
        ).fetchall()
        if rows:
            if rows != list(zip(ids, manifests, strict=True)):
                raise ValueError("Delegation changed")
            return ids
    with parent.change(group, "waiting_children") as db:
        if db.execute(
            "select 1 from links where child=? and result is not null", (parent.key,)
        ).fetchone():
            raise RuntimeError("Closed child")
        reserved = db.execute(
            "select coalesce(sum(grant_calls),0) from links where parent=?", (parent.key,)
        ).fetchone()[0]
        used = db.execute("select calls from runs where id=?", (parent.key,)).fetchone()[0]
        if used + reserved + sum(s.budget.calls for s in specs) > config["max_model_calls"]:
            raise RuntimeError("Insufficient grant")
        for i, key in enumerate(ids):
            db.execute("insert into runs values(?,?,0,0,0,NULL)", (key, manifests[i]))
            db.execute(
                "insert into links values(?,?,?,?,?,NULL)",
                (parent.key, group, i, key, specs[i].budget.calls),
            )
    return ids


def child_session(parent: Session, key: str) -> Session:
    """Open only a direct child with its recorded context."""
    with parent.journal.transaction() as db:
        row = db.execute(
            "select manifest from links join runs on child=id where parent=? and child=?",
            (parent.key, key),
        ).fetchone()
        if not row:
            raise PermissionError
    return parent.journal.open(key, ExecutionManifest(**json.loads(row[0])))


def finish(child: Session, output: Any) -> None:
    """Return unused capacity once on confirmed completion."""
    value = encode(asdict(ChildResult(child.key, "completed", output)))
    with child.journal.transaction() as db:
        row = db.execute("select result from links where child=?", (child.key,)).fetchone()
        if not row:
            raise ValueError("Not a child")
        if row[0] == value:
            return
    with child.change("finish", "child_result") as db:
        if db.execute(
            "select 1 from operations where run=? and output is null", (child.key,)
        ).fetchone():
            raise RuntimeError("Pending operation")
        if db.execute(
            "select 1 from links where parent=? and result is null", (child.key,)
        ).fetchone():
            raise RuntimeError("Pending children")
        if not db.execute(
            "update links set result=?,grant_calls=(select calls from runs where id=?) + "
            "(select coalesce(sum(grant_calls),0) from links where parent=?) "
            "where child=? and result is null",
            (value, child.key, child.key, child.key),
        ).rowcount:
            raise RuntimeError("Child already closed")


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
    return JoinResult(tuple(ChildResult(**json.loads(row[0])) for row in rows))


def schedule(
    parent: Session, group: str, specs: tuple[DelegationSpec, ...], run: Callable[[Session], Any]
) -> JoinResult:
    """Run outstanding children under the parent's concurrency limit."""
    keys = delegate(parent, group, specs)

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
        finish(child, run(child))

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


_schedule = schedule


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

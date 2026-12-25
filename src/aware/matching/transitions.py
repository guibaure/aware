"""Use identical component calls in direct and checkpointed pipelines."""

import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Any, TypeVar, cast
from urllib.parse import quote

from aware.execution import OperationContext, OperationResult, Session, digest

T = TypeVar("T")
SHARED = "shared:"  # Starts the path of a preparation that several invocations use.


@dataclass(frozen=True)
class Scope:
    """Bind a single invocation, including the loop occurrence and the catalogue revision.

    Attributes:
        session: The run that records.
        path: Location of the current transition.
        identity: Digest of the workflow and of the inputs of this invocation.
        model_stages: Opaque components that make one billable call per invocation.
        workflow: Identity of the compiled workflow, including its catalogue.
        root: Location of the invocation. The rest of `path` is the same in every invocation.
    """

    session: Session
    path: str
    identity: str
    model_stages: tuple[str, ...]
    workflow: str
    root: str


_current: ContextVar[Scope | None] = ContextVar("matching_scope", default=None)


@contextmanager
def recording(scope: Scope | None) -> Iterator[None]:
    """Restore the caller's context even when a nested component fails. None records nothing."""
    token = _current.set(scope)
    try:
        yield
    finally:
        _current.reset(token)


class RecoveryError(RuntimeError):
    """Stop the runner without treating a missing receipt as a failed ranking."""


class DecisionRequiredError(RuntimeError):
    """A person or an application must decide before this stage can continue."""


def checkpoint(
    name: str, invoke: Callable[..., T], *args: Any, shared: Callable[[], Any] | None = None
) -> T:
    """Memoise deterministic transitions and explicitly declared opaque model stages.

    Args:
        name: Name of the transition.
        invoke: Computes it.
        args: Its arguments.
        shared: For a preparation, returns what it depends on besides the compiled workflow.
            Every invocation with the same dependencies uses one copy, even in another run,
            unless this preparation asks a model: it then stays in its run.
    """
    scope = _current.get()
    if scope is None:
        return invoke(*args)
    from aware.matching.checkpoints import MatchingCodec

    codec = MatchingCodec()
    path = scope.path + "/" + quote(name, safe="")
    with recording(replace(scope, path=path)):
        if name in scope.model_stages:

            def opaque() -> T:
                with recording(None):  # Its own calls belong to this one.
                    return invoke(*args)

            return model_call("invoke", {"identity": scope.identity}, opaque)
        session = scope.session
        copy = ""
        if shared is not None:
            transition = path.removeprefix(scope.root)
            # Nothing tells whether two opaque catalogues are the same, so they share nothing.
            with suppress(TypeError):
                copy = SHARED + digest([scope.workflow, transition, codec.encode(shared())])
        with session.journal.transaction() as db:
            row = db.execute(
                "select identity,data from matching_steps where run=? and path=?",
                (session.key, path),
            ).fetchone()
            saved = _copy(db, session, copy)
        if row and row[0] != scope.identity:
            raise RecoveryError("Matching input changed")
        if row and row[1] != copy:
            return cast(T, codec.decode(row[1]))
        if row and saved:
            return cast(T, codec.decode(saved))
        if not saved:
            try:
                result = invoke(*args)
            except DecisionRequiredError as exc:
                raise RecoveryError(f"Decision required by {name}: {exc}") from exc
        try:
            data = saved or codec.encode(result)
            with session.change(path, "checkpoint") as db:
                if copy:
                    data = saved or _share(db, session, path, copy, data)
                db.execute(
                    "insert into matching_steps values(?,?,?,?)",
                    (session.key, path, scope.identity, copy or data),
                )
        except Exception as exc:
            raise RecoveryError("Cannot persist matching transition") from exc
        return cast(T, codec.decode(data)) if copy else result


def _copy(db: sqlite3.Connection, session: Session, copy: str) -> str | None:
    """Read a shared preparation: the one of this run, or else the one of the journal."""
    row = db.execute(
        "select data from matching_steps where run in (?,'') and path=? order by run desc",
        (session.key, copy),
    ).fetchone()
    return row[0] if row else None


def _share(db: sqlite3.Connection, session: Session, path: str, copy: str, data: str) -> str:
    """Save a preparation once, for the journal, or for this run if a model contributed to it.

    Returns:
        The saved preparation. Another run may have saved it first.
    """
    asked = db.execute(
        "select 1 from operations where run=? and substr(location,1,?)=?",
        (session.key, len(path) + 1, path + "/"),
    ).fetchone()
    db.execute(
        "insert or ignore into matching_steps values(?,?,'',?)",
        (session.key if asked else "", copy, data),
    )
    return _copy(db, session, copy) or data


def model_call(name: str, inputs: Any, invoke: Callable[[], T]) -> T:
    """Journal a declared model call before interpreting its response."""
    scope = _current.get()
    if scope is None:
        return invoke()
    from aware.matching.checkpoints import MatchingCodec

    codec = MatchingCodec()

    def execute(op: OperationContext) -> OperationResult:
        value = invoke()
        usage = value.get("usage", {}) if isinstance(value, dict) else {}
        return OperationResult(codec.encode(value), usage)

    try:
        data = scope.session.perform(
            scope.path + "/" + quote(name, safe=""),
            {"identity": scope.identity, "request": inputs},
            execute,
            str,
            model=True,
        )
        return cast(T, codec.decode(data))
    except Exception as exc:
        raise RecoveryError("Matching model operation requires recovery") from exc

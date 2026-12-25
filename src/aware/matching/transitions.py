"""Use identical component calls in direct and checkpointed pipelines."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Any, TypeVar, cast
from urllib.parse import quote

from aware.execution import OperationContext, OperationResult, Session

T = TypeVar("T")


@dataclass(frozen=True)
class Scope:
    """Bind a single invocation, including the loop occurrence and the catalogue revision."""

    session: Session
    path: str
    identity: str
    model_stages: tuple[str, ...]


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


def checkpoint(name: str, invoke: Callable[..., T], *args: Any) -> T:
    """Memoise deterministic transitions and explicitly declared opaque model stages."""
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
        with session.journal.transaction() as db:
            row = db.execute(
                "select identity,data from matching_steps where run=? and path=?",
                (session.key, path),
            ).fetchone()
        if row:
            if row[0] != scope.identity:
                raise RecoveryError("Matching input changed")
            return cast(T, codec.decode(row[1]))
        try:
            result = invoke(*args)
        except DecisionRequiredError as exc:
            raise RecoveryError(f"Decision required by {name}: {exc}") from exc
        try:
            encoded = codec.encode(result)
            with session.change(path, "checkpoint") as db:
                db.execute(
                    "insert into matching_steps values(?,?,?,?)",
                    (session.key, path, scope.identity, encoded),
                )
        except Exception as exc:
            raise RecoveryError("Cannot persist matching transition") from exc
        return result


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

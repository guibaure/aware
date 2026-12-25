"""Run workflows one saved step at a time."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from collections.abc import Callable, Mapping
from dataclasses import asdict, replace
from typing import Generic, cast

from aware.agents import WaitingChildrenError
from aware.composition import CompiledBranch, compile_workflow
from aware.contracts import (
    AgentDriver,
    RunResult,
    State,
    Step,
    WorkflowDefinition,
    WorkflowTool,
)
from aware.execution import (
    OperationContext,
    OperationPendingError,
    OperationResult,
    Session,
    digest,
)
from aware.objectives import Acceptance, ObjectiveSpec, Rules, assess, unassessed
from aware.policies import ActionPolicy
from aware.storage import (
    JournalRunStore,
    JsonCodec,
    RunEvent,
    RunRecord,
    RunStore,
    WorkflowCodec,
)

_UNSET = object()


def _set(row: RunRecord, **fields: object) -> None:
    cast("dict[str, object]", row).update(fields)


def _pending(row: RunRecord) -> str:
    return cast(str, row["pending_tool"])


class WorkflowRunner(Generic[State]):
    """Runs a declared workflow or an agent driver, and saves every step.

    A run stops when it completes or fails, when a tool needs approval, or when the
    outcome of an external effect is unknown. `resume` continues it, in this process or
    in another.

    Args:
        tools: The available tools, keyed by their names.
        store: Where to keep the checkpoints and the events.
        definition: The workflow to run. Provide either this or `driver`.
        driver: The agent that chooses the tools. Provide either this or `definition`.
        policies: Action policy of each tool, by tool name, or a function that returns the
            policy for the current state. ActionPolicy gives the default.
        codec: Converts the state to text and back. JSON by default.
        max_steps: Number of steps after which a run stops as "limit_reached".
        session: Durable run to use in place of `store`. Its journal provides the rules, and
            its manifest declares the same objective.
        model_tools: Names of the tools that make one model call. They require a session.
        model_driver: Whether each choice of the driver is a model call.
        rules: The evaluators, constraints and preferences that the objectives name.

    Raises:
        ValueError: If the arguments are inconsistent, for example when the workflow uses
            an unknown tool, or an objective an unknown rule.
    """

    def __init__(
        self,
        tools: Mapping[str, WorkflowTool[State]],
        store: RunStore | None = None,
        *,
        definition: WorkflowDefinition[State] | None = None,
        driver: AgentDriver[State] | None = None,
        policies: Mapping[str, ActionPolicy | Callable[[State], ActionPolicy]] | None = None,
        codec: WorkflowCodec[State] | None = None,
        max_steps: int | None = None,
        session: Session | None = None,
        model_tools: tuple[str, ...] = (),
        model_driver: bool = False,
        rules: Rules | None = None,
    ):
        if (definition is None) == (driver is None):
            raise ValueError("provide either a workflow definition or an agent driver")
        if session is not None:
            if max_steps is not None and max_steps != session.settings["max_steps"]:
                raise ValueError("Step budget differs from manifest")
            max_steps = session.settings["max_steps"]
        if max_steps is None:
            max_steps = 32
        if not set(model_tools) <= tools.keys() or (
            (model_tools or model_driver) and session is None
        ):
            raise ValueError("Model accounting requires registered tools and a session")
        self.session = session
        self.model_tools = model_tools
        self.model_driver = model_driver
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        if any(name != tool.name for name, tool in tools.items()):
            raise ValueError("tool keys must equal tool names")
        self.tools = dict(tools)
        if store is None:
            if session is None:
                raise ValueError("A store or session is required")
            store = JournalRunStore(session)
        self.store = store
        self.definition = definition
        self.driver = driver
        self.identity = (
            definition.identity if definition else cast(AgentDriver[State], driver).identity
        )
        self.objective = (
            definition.objective if definition else cast(AgentDriver[State], driver).objective
        )
        if session is not None:
            if rules is not None:
                raise ValueError("The journal of the session provides the rules")
            if not session.objective.extends(self.objective):
                raise ValueError("Objective differs from manifest")
            self.objective = session.objective
            rules = session.journal.rules
            if definition:
                definition = replace(definition, objective=self.objective)
        compiled = compile_workflow(definition, self.tools) if definition else None
        self.steps = {step.name: step for step in compiled.steps} if compiled else {}
        self.start_step = compiled.start if compiled else None
        self.objectives = compiled.objectives if compiled else {}
        self.nested = compiled.nested if compiled else {}
        if session is not None and self.nested:
            # The manifest fixes the objective of the workflow, but not those that it contains.
            declared = {name: asdict(objective) for name, objective in self.nested.items()}
            self.identity += ":" + digest(declared)
        self.rules = rules or {}
        for objective in (self.objective, *self.nested.values()):
            objective.require(self.rules)
        self.policies = {
            name: rule if callable(rule) else ActionPolicy(rule)
            for name, rule in (policies or {}).items()
        }
        self.codec = codec or JsonCodec()
        self.max_steps = max_steps

    def start(self, state: State, *, run_id: str | None = None) -> RunResult[State]:
        """Create a run and execute it until it stops.

        Args:
            state: The initial state. The codec must be able to encode it.
            run_id: Identifier of the run. A random one by default.

        Returns:
            The state of the run when it stopped.
        """
        if self.session:
            if run_id is not None and run_id != self.session.key:
                raise ValueError("Session run ID mismatch")
            run_id = self.session.key
        row: RunRecord = {
            "run_id": run_id or uuid.uuid4().hex,
            "workflow_id": self.identity,
            "status": "ready",
            "state": self.codec.encode(state),
            "step_count": 0,
            "next_step": self.start_step,
            "pending_tool": None,
            "approved": 0,
            "error": "",
        }
        self.store.create(row)
        return self._advance(row)

    def resume(
        self,
        run_id: str,
        *,
        approve: bool | None = None,
        resolution: str | None = None,
        completed_state: State | object = _UNSET,
        edited_state: State | object = _UNSET,
    ) -> RunResult[State]:
        """Continue a stopped run.

        Args:
            run_id: Identifier of the run.
            approve: Answer to a pending approval. True runs the tool, False rejects it.
            resolution: "retry" runs the last step again, after an uncertain effect, a failure
                or a used step budget. "completed" states that an uncertain effect took place.
            completed_state: The state after the effect. "completed" requires it.
            edited_state: State to continue with, when the reviewer changes it or supplies a
                missing input. It requires an approval.

        Returns:
            The state of the run when it stopped again. A run that waits for an answer is
            returned unchanged if none is given.

        Raises:
            KeyError: If the run is unknown.
            ValueError: If the run belongs to another workflow, if the answer does not fit its
                status, or if "completed" is not the way to settle the operation that the
                session still waits for.
        """
        if self.session and run_id != self.session.key:
            raise ValueError("Session run ID mismatch")
        row = self.store.load(run_id)
        if row["workflow_id"] != self.identity:
            raise ValueError("run belongs to a different workflow")
        edited = edited_state is not _UNSET
        if edited and not (approve and row["status"] == "awaiting_approval"):
            raise ValueError("an edited state requires the approval of a waiting run")
        if row["status"] in {"waiting_children", "waiting_operation"}:
            _set(row, status="ready")
        if row["status"] == "awaiting_approval":
            if approve is None:
                return self._result(row)
            if not approve:
                _set(row, status="rejected", error="action rejected")
                self.store.save(row, event=(_pending(row), "rejected"))
                return self._result(row)
            _set(row, status="ready", approved=1, error="")
            if edited:
                row["state"] = self.codec.encode(cast(State, edited_state))
            self.store.save(
                row, event=(_pending(row), "approved_with_edits" if edited else "approved")
            )
        elif row["status"] == "uncertain":
            if resolution is None:
                return self._result(row)
            if resolution == "completed":
                if completed_state is _UNSET:
                    raise ValueError("completed resolution requires the resulting state")
                state = cast(State, completed_state)
                if not self._settle(row, state):
                    self._complete(row, _pending(row), state, "resolved_completed")
                return self._advance(row) if row["status"] == "ready" else self._result(row)
            if resolution != "retry":
                raise ValueError("resolution must be retry or completed")
            _set(row, status="ready", error="")
            self.store.save(row, event=(_pending(row), "retry_authorized"))
        elif row["status"] in {"failed", "limit_reached"} and approve is None:
            if resolution is None:
                return self._result(row)
            if resolution != "retry":
                raise ValueError("a run that failed or used its steps can only be retried")
            _set(row, status="ready", error="")
            step = row["pending_tool"] or row["next_step"] or "driver"
            self.store.save(row, event=(step, "retry_authorized"))
        elif approve is not None or resolution is not None:
            raise ValueError("run is not waiting for approval or resolution")
        if row["status"] != "ready":
            return self._result(row)
        return self._advance(row, retry=resolution == "retry")

    def _advance(self, row: RunRecord, *, retry: bool = False) -> RunResult[State]:
        while True:
            if self.definition:
                current = row["next_step"]
                if current is None:
                    row["status"] = "completed"
                    self.store.save(row)
                    return self._result(row)
                step = self.steps[current]
                tool_name = None if isinstance(step, CompiledBranch) else step.tool
            elif row["pending_tool"]:
                tool_name = row["pending_tool"]
            else:
                try:
                    tool_name = self._choose(row, retry)
                except Exception as exc:
                    _set(row, status="failed", error=f"driver: {exc}")
                    self.store.save(row)
                    return self._result(row)
                if tool_name is None:
                    row["status"] = "completed"
                    self.store.save(row)
                    return self._result(row)
            if row["step_count"] >= self.max_steps:
                _set(row, status="limit_reached", error="step limit reached")
                self.store.save(row)
                return self._result(row)
            if self.definition and isinstance(step, CompiledBranch):
                self._branch(row, step)
                if row["status"] == "failed":
                    return self._result(row)
                continue
            tool_name = cast(str, tool_name)
            tool = self.tools.get(tool_name)
            if tool is None:
                _set(row, status="failed", error=f"unknown tool {tool_name!r}")
                self.store.save(row)
                return self._result(row)
            try:
                policy = self._policy(tool, row)
            except Exception as exc:
                _set(
                    row,
                    status="failed",
                    pending_tool=tool_name,
                    error=f"policy {tool_name}: {exc}",
                )
                self.store.save(row, event=(tool_name, "failed"))
                return self._result(row)
            if policy == ActionPolicy.FORBIDDEN:
                _set(row, status="forbidden", pending_tool=tool_name, error="action forbidden")
                self.store.save(row, event=(tool_name, "forbidden"))
                return self._result(row)
            if policy == ActionPolicy.APPROVAL and not row["approved"]:
                _set(row, status="awaiting_approval", pending_tool=tool_name)
                self.store.save(row, event=(tool_name, "approval_requested"))
                return self._result(row)
            key = hashlib.sha256(
                f"{row['run_id']}:{row['step_count']}:{tool_name}".encode()
            ).hexdigest()
            if tool.external_effect:
                _set(row, status="uncertain", pending_tool=tool_name)
                self.store.save(row, event=(tool_name, "effect_started"))
            try:
                state = self._invoke(row, tool, key, retry)
                retry = False
            except (WaitingChildrenError, OperationPendingError) as exc:
                waiting = isinstance(exc, WaitingChildrenError)
                status = "waiting_children" if waiting else "waiting_operation"
                _set(row, status=status, pending_tool=tool_name)
                self.store.save(row, event=(tool_name, status))
                return self._result(row)
            except Exception as exc:
                _set(
                    row,
                    status="uncertain" if tool.external_effect else "failed",
                    pending_tool=tool_name,
                    error=f"{type(exc).__name__}: {exc}",
                )
                self.store.save(row, event=(tool_name, row["status"]))
                return self._result(row)
            if isinstance(self.store, JournalRunStore) and tool.durable is None:
                if row["status"] == "completed":
                    return self._result(row)
                continue
            try:
                self._complete(row, tool_name, state, "completed")
            except (TypeError, ValueError) as exc:
                _set(
                    row,
                    status="uncertain" if tool.external_effect else "failed",
                    pending_tool=tool_name,
                    error=f"cannot persist tool result: {exc}",
                )
                self.store.save(row, event=(tool_name, row["status"]))
                return self._result(row)
            if row["status"] == "completed":
                return self._result(row)

    def _choose(self, row: RunRecord, retry: bool) -> str | None:
        driver = cast(AgentDriver[State], self.driver)
        if self.session is None:
            return driver.choose(self.codec.decode(row["state"]), tuple(self.tools))

        def choose(op: OperationContext) -> OperationResult:
            return OperationResult(
                driver.choose(self.codec.decode(op.inputs["state"]), tuple(op.inputs["tools"])), {}
            )

        return cast(
            str | None,
            self.session.perform(
                f"driver/{row['step_count']}",
                {"state": row["state"], "tools": list(self.tools), "identity": self.identity},
                choose,
                lambda value: value,
                model=self.model_driver,
                retry=retry,
            ),
        )

    def _invoke(self, row: RunRecord, tool: WorkflowTool[State], key: str, retry: bool) -> State:
        if self.session is None:
            return tool.run(self.codec.decode(row["state"]), key)

        if tool.durable is not None:
            previous = self.session.retry_pending, self.session.objective
            self.session.retry_pending = self.session.retry_pending or retry
            self.session.objective = self.objectives.get(row["next_step"] or "", self.objective)
            try:
                return tool.durable(self.codec.decode(row["state"]), key, self.session)
            finally:
                self.session.retry_pending, self.session.objective = previous

        def invoke(op: OperationContext) -> OperationResult:
            state = tool.run(self.codec.decode(op.inputs["state"]), key)
            return OperationResult(self.codec.encode(state), {})

        return self.codec.decode(
            self.session.perform(
                f"tool/{row['step_count']}/{tool.name}",
                {"state": row["state"], "key": key, "identity": self.identity},
                invoke,
                lambda value: value,
                model=tool.name in self.model_tools,
                commit=self._commit(row, tool.name, "completed"),
                retry=retry,
            )
        )

    def _commit(
        self, row: RunRecord, tool_name: str, outcome: str
    ) -> Callable[[sqlite3.Connection, str], None] | None:
        """Save the transition with the output of its operation, if one database holds both."""
        store = self.store
        if not isinstance(store, JournalRunStore):
            return None

        def commit(db: sqlite3.Connection, encoded: str) -> None:
            next_row = row.copy()
            self._transition(next_row, encoded)
            store.write(db, next_row, (tool_name, outcome))
            row.update(next_row)

        return commit

    def _policy(self, tool: WorkflowTool[State], row: RunRecord) -> ActionPolicy:
        rule = self.policies.get(tool.name)
        if rule is None:
            return ActionPolicy.FORBIDDEN if tool.external_effect else ActionPolicy.AUTOMATIC
        policy = ActionPolicy(rule(self.codec.decode(row["state"]))) if callable(rule) else rule
        if self.session and policy == ActionPolicy.APPROVAL:
            mode = self.session.settings["approval_policy"]
            if mode != "manual":
                return ActionPolicy(mode)
        return policy

    def _branch(self, row: RunRecord, step: CompiledBranch[State]) -> None:
        row["step_count"] += 1
        try:
            choice = step.choose(self.codec.decode(row["state"]))
            if choice is not None and choice not in step.targets:
                raise ValueError(f"undeclared branch target {choice!r}")
            destination = step.exit_step if choice is None else step.targets[choice]
        except Exception as exc:
            _set(row, status="failed", error=f"branch {step.name}: {exc}")
            self.store.save(row, event=(step.name, "failed"))
            return
        _set(row, next_step=destination, pending_tool=None, approved=0, error="")
        self.store.save(row, event=(step.name, "branch:" + json.dumps(destination)))

    def _complete(
        self, row: RunRecord, tool_name: str, state: State, outcome: str
    ) -> RunResult[State]:
        self._transition(row, self.codec.encode(state))
        self.store.save(row, event=(tool_name, outcome))
        return self._result(row)

    def _settle(self, row: RunRecord, state: State) -> bool:
        """Give the journal the known outcome of a step, whose operation would stay pending.

        Returns:
            Whether the transition of the run was saved too.
        """
        if self.session is None:
            return False
        with self.session.journal.transaction() as db:
            pending = db.execute(
                "select o.location,o.input,o.attempt,coalesce(o.raw,a.raw) from operations o "
                "join attempts a on a.id=o.attempt where o.run=? and o.output is null",
                (self.session.key,),
            ).fetchall()

        def sent(op: OperationContext) -> OperationResult:
            raise RuntimeError("The effect took place")

        commit = self._commit(row, _pending(row), "resolved_completed")
        for location, saved, attempt, raw in pending:
            if location != f"tool/{row['step_count']}/{_pending(row)}":
                raise ValueError(f"Reconcile the operation {location!r} of this step, then retry")
            if raw is not None:
                raise ValueError("The reply of this step is saved: resume with a retry")
            known = OperationResult(self.codec.encode(state), {})
            self.session.reconcile(location, attempt, known, "resolved_completed")
            inputs, model = json.loads(saved)
            self.session.perform(
                location, inputs, sent, lambda value: value, model=model, commit=commit
            )
        return bool(pending) and commit is not None

    def _transition(self, row: RunRecord, encoded: str) -> None:
        next_step = (
            cast(Step, self.steps[cast(str, row["next_step"])]).next_step
            if self.definition
            else None
        )
        _set(
            row,
            status="ready",
            state=encoded,
            step_count=row["step_count"] + 1,
            next_step=next_step,
            pending_tool=None,
            approved=0,
            error="",
        )
        if self.definition and next_step is None:
            row["status"] = "completed"

    def _result(self, row: RunRecord) -> RunResult[State]:
        state = self.codec.decode(row["state"])
        observations = self.session.observations() if self.session else ()
        trace = self.store.events(row["run_id"])
        completed = row["status"] == "completed"
        visited = self._visited(trace) if completed else set()

        def judge(objective: ObjectiveSpec, ran: bool) -> Acceptance:
            if not ran:
                return unassessed(objective)
            return assess(objective, state, observations, self.rules)

        return RunResult(
            row["run_id"],
            row["status"],
            state,
            row["step_count"],
            row["pending_tool"],
            row["error"],
            trace,
            judge(self.objective, completed),
            {
                name: judge(objective, any(step.startswith(name + "/") for step in visited))
                for name, objective in self.nested.items()
            },
        )

    def _visited(self, trace: tuple[RunEvent, ...]) -> set[str]:
        """Follow the saved events from the first step, to tell which steps ran."""
        visited = set()
        current = self.start_step
        for event in trace:
            branch = event["outcome"].startswith("branch:")
            if current and (branch or event["outcome"] in {"completed", "resolved_completed"}):
                visited.add(current)
                current = (
                    json.loads(event["outcome"].removeprefix("branch:"))
                    if branch
                    else cast(Step, self.steps[current]).next_step
                )
        return visited

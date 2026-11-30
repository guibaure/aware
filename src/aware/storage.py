from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Generic, Protocol, TypedDict, TypeVar, cast

State = TypeVar("State")


class WorkflowCodec(Protocol[State]):
    def encode(self, value: State) -> str: ...

    def decode(self, value: str) -> State: ...


class JsonCodec(Generic[State]):
    def encode(self, value: State) -> str:
        return json.dumps(value, ensure_ascii=False, allow_nan=False)

    def decode(self, value: str) -> State:
        return json.loads(value)


class RunRecord(TypedDict):
    run_id: str
    workflow_id: str
    status: str
    state: str
    step_count: int
    next_step: str | None
    pending_tool: str | None
    approved: int
    error: str


class RunEvent(TypedDict):
    step_count: int
    tool: str
    outcome: str


class RunStore(Protocol):
    """Store encoded checkpoints; save must commit the row and event atomically."""

    def create(self, row: RunRecord) -> None: ...

    def load(self, run_id: str) -> RunRecord: ...

    def save(self, row: RunRecord, *, event: tuple[str, str] | None = None) -> None: ...

    def events(self, run_id: str) -> tuple[RunEvent, ...]: ...


class SQLiteRunStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as connection:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY, workflow_id TEXT NOT NULL, status TEXT NOT NULL,
                    state TEXT NOT NULL, step_count INTEGER NOT NULL, next_step TEXT,
                    pending_tool TEXT, approved INTEGER NOT NULL, error TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL,
                    step_count INTEGER NOT NULL, tool TEXT NOT NULL, outcome TEXT NOT NULL,
                    FOREIGN KEY(run_id) REFERENCES runs(run_id)
                );
            """)

    def create(self, row: RunRecord) -> None:
        with sqlite3.connect(self.path) as connection:
            connection.execute(
                "INSERT INTO runs VALUES (:run_id,:workflow_id,:status,:state,:step_count,"
                ":next_step,:pending_tool,:approved,:error)", row,
            )

    def load(self, run_id: str) -> RunRecord:
        with sqlite3.connect(self.path) as connection:
            connection.row_factory = sqlite3.Row
            row = connection.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(f"unknown run {run_id!r}")
        return cast(RunRecord, dict(row))

    def save(self, row: RunRecord, *, event: tuple[str, str] | None = None) -> None:
        with sqlite3.connect(self.path) as connection:
            connection.execute(
                "UPDATE runs SET status=:status,state=:state,step_count=:step_count,"
                "next_step=:next_step,pending_tool=:pending_tool,approved=:approved,"
                "error=:error WHERE run_id=:run_id", row,
            )
            if event is not None:
                connection.execute(
                    "INSERT INTO events(run_id,step_count,tool,outcome) VALUES (?,?,?,?)",
                    (row["run_id"], row["step_count"], *event),
                )

    def events(self, run_id: str) -> tuple[RunEvent, ...]:
        with sqlite3.connect(self.path) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                "SELECT step_count,tool,outcome FROM events WHERE run_id=? ORDER BY id", (run_id,)
            ).fetchall()
        return tuple(cast(RunEvent, dict(row)) for row in rows)

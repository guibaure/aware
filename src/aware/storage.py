from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, NamedTuple, Protocol, TypedDict, TypeVar, cast

State = TypeVar("State")


class WorkflowCodec(Protocol[State]):
    def encode(self, value: State) -> str: ...

    def decode(self, value: str) -> State: ...


class JsonCodec(Generic[State]):
    def encode(self, value: State) -> str:
        return json.dumps(value, ensure_ascii=False, allow_nan=False)

    def decode(self, value: str) -> State:
        return cast(State, json.loads(value))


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


class CampaignRecord(NamedTuple):
    campaign_id: str
    dataset_id: str
    case_fingerprint: str
    workflow_id: str
    evaluator_id: str
    configurations: str


@dataclass(frozen=True)
class CaseReservation:
    claimed: bool
    status: str
    result: str | None


class BenchmarkStore(Protocol):
    """Reserve each case atomically before execution and retain encoded results."""

    def register(self, campaign: CampaignRecord) -> None:
        """Register or verify an identical campaign; reject a changed identity."""
        ...

    def reserve(self, campaign_id: str, configuration: str, case_id: str) -> CaseReservation:
        """Commit an uncertain reservation or return its previously stored outcome."""
        ...

    def record_result(
        self, campaign_id: str, configuration: str, case_id: str, result: str
    ) -> None: ...

    def resolve(
        self, campaign_id: str, configuration: str, case_id: str, *, result: str | None
    ) -> None:
        """Resolve an uncertain case; None authorizes retry by removing its reservation."""
        ...


class SQLiteRunStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as connection:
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
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute(
                "INSERT INTO runs VALUES (:run_id,:workflow_id,:status,:state,:step_count,"
                ":next_step,:pending_tool,:approved,:error)",
                row,
            )

    def load(self, run_id: str) -> RunRecord:
        with closing(sqlite3.connect(self.path)) as connection:
            connection.row_factory = sqlite3.Row
            row = connection.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(f"unknown run {run_id!r}")
        return cast(RunRecord, dict(row))

    def save(self, row: RunRecord, *, event: tuple[str, str] | None = None) -> None:
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute(
                "UPDATE runs SET status=:status,state=:state,step_count=:step_count,"
                "next_step=:next_step,pending_tool=:pending_tool,approved=:approved,"
                "error=:error WHERE run_id=:run_id",
                row,
            )
            if event is not None:
                connection.execute(
                    "INSERT INTO events(run_id,step_count,tool,outcome) VALUES (?,?,?,?)",
                    (row["run_id"], row["step_count"], *event),
                )

    def events(self, run_id: str) -> tuple[RunEvent, ...]:
        with closing(sqlite3.connect(self.path)) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                "SELECT step_count,tool,outcome FROM events WHERE run_id=? ORDER BY id", (run_id,)
            ).fetchall()
        return tuple(cast(RunEvent, dict(row)) for row in rows)


class SQLiteBenchmarkStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as connection:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS campaigns (
                    campaign_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL,
                    case_fingerprint TEXT NOT NULL, workflow_id TEXT NOT NULL,
                    evaluator_id TEXT NOT NULL, configurations TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS outcomes (
                    campaign_id TEXT NOT NULL, configuration TEXT NOT NULL,
                    case_id TEXT NOT NULL, status TEXT NOT NULL,
                    result TEXT,
                    PRIMARY KEY(campaign_id, configuration, case_id)
                );
            """)

    def register(self, campaign: CampaignRecord) -> None:
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("INSERT OR IGNORE INTO campaigns VALUES (?,?,?,?,?,?)", campaign)
            recorded = connection.execute(
                "SELECT * FROM campaigns WHERE campaign_id=?", (campaign.campaign_id,)
            ).fetchone()
            if recorded != campaign:
                raise ValueError("campaign identity or configurations changed during resume")

    def reserve(self, campaign_id: str, configuration: str, case_id: str) -> CaseReservation:
        with closing(sqlite3.connect(self.path)) as connection, connection:
            cursor = connection.execute(
                "INSERT OR IGNORE INTO outcomes VALUES (?,?,?,?,?)",
                (campaign_id, configuration, case_id, "uncertain", None),
            )
            claimed = cursor.rowcount == 1
            stored = connection.execute(
                "SELECT status,result FROM outcomes "
                "WHERE campaign_id=? AND configuration=? AND case_id=?",
                (campaign_id, configuration, case_id),
            ).fetchone()
        return CaseReservation(claimed, *stored)

    def record_result(
        self, campaign_id: str, configuration: str, case_id: str, result: str
    ) -> None:
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute(
                "UPDATE outcomes SET status='completed',result=? "
                "WHERE campaign_id=? AND configuration=? AND case_id=?",
                (result, campaign_id, configuration, case_id),
            )

    def resolve(
        self, campaign_id: str, configuration: str, case_id: str, *, result: str | None
    ) -> None:
        with closing(sqlite3.connect(self.path)) as connection, connection:
            row = connection.execute(
                "SELECT status FROM outcomes WHERE campaign_id=? AND configuration=? AND case_id=?",
                (campaign_id, configuration, case_id),
            ).fetchone()
            if row is None or row[0] != "uncertain":
                raise ValueError("case has no uncertain execution to resolve")
            if result is None:
                connection.execute(
                    "DELETE FROM outcomes WHERE campaign_id=? AND configuration=? AND case_id=?",
                    (campaign_id, configuration, case_id),
                )
            else:
                connection.execute(
                    "UPDATE outcomes SET status='completed',result=? "
                    "WHERE campaign_id=? AND configuration=? AND case_id=?",
                    (result, campaign_id, configuration, case_id),
                )

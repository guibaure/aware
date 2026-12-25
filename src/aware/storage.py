"""Storage contracts for runs and benchmarks, with their SQLite implementations."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, NamedTuple, Protocol, TypedDict, TypeVar, cast

from aware.execution import Session, encode

State = TypeVar("State")


class WorkflowCodec(Protocol[State]):
    """Converts values to text for storage, and back."""

    def encode(self, value: State) -> str:
        """Return the text that represents a value."""
        ...

    def decode(self, value: str) -> State:
        """Return the value that a text represents."""
        ...


class JsonCodec(Generic[State]):
    """Represents values as JSON. Tuples come back as lists."""

    def encode(self, value: State) -> str:
        """Return a value as JSON.

        Raises:
            TypeError: If part of the value has no JSON form.
            ValueError: If the value contains NaN or an infinity.
        """
        return json.dumps(value, ensure_ascii=False, allow_nan=False)

    def decode(self, value: str) -> State:
        """Return the value that a JSON text represents."""
        return cast(State, json.loads(value))


class RunRecord(TypedDict):
    """The checkpoint of a run.

    Attributes:
        run_id: Identifier of the run.
        workflow_id: Identity of the workflow or the driver.
        status: "ready" between two steps, otherwise a status of RunResult.
        state: The encoded state.
        step_count: Number of tools completed and branches evaluated.
        next_step: Qualified name of the next step. None at the end, or with a driver.
        pending_tool: Tool that waits for an answer, or that failed.
        approved: 1 if the pending tool is approved, otherwise 0.
        error: Reason why the run stopped, or an empty string.
    """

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
    """One entry in the trace of a run.

    Attributes:
        step_count: Step count when the event was recorded.
        tool: Name of the tool or of the branch.
        outcome: What happened, such as "approved", "completed" or "failed".
    """

    step_count: int
    tool: str
    outcome: str


class RunStore(Protocol):
    """Store encoded checkpoints; save must commit the row and event atomically."""

    def create(self, row: RunRecord) -> None:
        """Insert a new run."""
        ...

    def load(self, run_id: str) -> RunRecord:
        """Return the checkpoint of a run.

        Raises:
            KeyError: If the run is unknown.
        """
        ...

    def save(self, row: RunRecord, *, event: tuple[str, str] | None = None) -> None:
        """Replace the checkpoint of a run.

        Args:
            row: The new checkpoint.
            event: Tool and outcome to add to the trace, if any.
        """
        ...

    def events(self, run_id: str) -> tuple[RunEvent, ...]:
        """Return the trace of a run, oldest event first."""
        ...


class CampaignRecord(NamedTuple):
    """What must stay the same for a campaign to resume.

    Attributes:
        campaign_id: Identifier of the campaign.
        dataset_id: Name and version of the dataset.
        case_fingerprint: SHA-256 of the cases.
        workflow_id: Name and version of the evaluated workflow.
        evaluator_id: Name and version of the evaluator.
        configurations: SHA-256 of each configuration by name, as a JSON object.
    """

    campaign_id: str
    dataset_id: str
    case_fingerprint: str
    workflow_id: str
    evaluator_id: str
    configurations: str


@dataclass(frozen=True)
class CaseReservation:
    """The answer to a request to run a case.

    Attributes:
        claimed: Whether the caller now holds the case and must run it.
        status: "completed" once a result is stored, "uncertain" before.
        result: The encoded result, or None.
    """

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
    ) -> None:
        """Store the encoded result of a reserved case."""
        ...

    def resolve(
        self, campaign_id: str, configuration: str, case_id: str, *, result: str | None
    ) -> None:
        """Resolve an uncertain case; None authorizes retry by removing its reservation."""
        ...


class SQLiteRunStore:
    """Keeps runs and their events in a SQLite file.

    Args:
        path: The database file. It is created if needed, with its parent folders.
    """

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
        """Insert a new run.

        Raises:
            sqlite3.IntegrityError: If the identifier is already in use.
        """
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute(
                "INSERT INTO runs VALUES (:run_id,:workflow_id,:status,:state,:step_count,"
                ":next_step,:pending_tool,:approved,:error)",
                row,
            )

    def load(self, run_id: str) -> RunRecord:
        """Return the checkpoint of a run.

        Raises:
            KeyError: If the run is unknown.
        """
        with closing(sqlite3.connect(self.path)) as connection:
            connection.row_factory = sqlite3.Row
            row = connection.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(f"unknown run {run_id!r}")
        return cast(RunRecord, dict(row))

    def save(self, row: RunRecord, *, event: tuple[str, str] | None = None) -> None:
        """Replace the checkpoint of a run, and add the event in the same transaction.

        Args:
            row: The new checkpoint.
            event: Tool and outcome to add to the trace, if any.
        """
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
        """Return the trace of a run, oldest event first."""
        with closing(sqlite3.connect(self.path)) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                "SELECT step_count,tool,outcome FROM events WHERE run_id=? ORDER BY id", (run_id,)
            ).fetchall()
        return tuple(cast(RunEvent, dict(row)) for row in rows)


OUTPUT_SCHEMA = """
CREATE TABLE IF NOT EXISTS outputs(
  campaign TEXT,configuration TEXT,case_id TEXT,identity TEXT,data TEXT,
  PRIMARY KEY(campaign,configuration,case_id));
CREATE TABLE IF NOT EXISTS execution_failures(
  campaign TEXT,configuration TEXT,case_id TEXT,identity TEXT,
  PRIMARY KEY(campaign,configuration,case_id));
CREATE TABLE IF NOT EXISTS scores(
  campaign TEXT,configuration TEXT,case_id TEXT,evaluator TEXT,labels TEXT,data TEXT,
  PRIMARY KEY(campaign,configuration,case_id,evaluator,labels));
"""


class OutputArchive:
    """Store immutable outputs independently of their evaluator and references."""

    def __init__(self, path: Path):
        self.path = path

    def save(self, key: tuple[str, str, str], identity: str, data: str) -> None:
        """Publish the complete output before invoking an evaluator."""
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("insert or ignore into outputs values (?,?,?,?,?)", (*key, identity, data))
            if db.execute(
                "select identity,data from outputs "
                "where campaign=? and configuration=? and case_id=?",
                key,
            ).fetchone() != (identity, data):
                raise ValueError("Output identity or content changed")

    def load(self, key: tuple[str, str, str], identity: str) -> str | None:
        """Reject a changed case, dataset, workflow or configuration."""
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute(
                "select identity,data from outputs "
                "where campaign=? and configuration=? and case_id=?",
                key,
            ).fetchone()
        if row and row[0] != identity:
            raise ValueError("Execution input changed")
        return row[1] if row else None

    def save_failure(self, key: tuple[str, str, str], identity: str) -> None:
        """Record an execution failure without changing any saved output."""
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "insert or ignore into execution_failures values (?,?,?,?)", (*key, identity)
            )
            self._failed(db, key, identity)

    def failed(self, key: tuple[str, str, str], identity: str) -> bool:
        """Check whether execution failed for this input."""
        with closing(sqlite3.connect(self.path)) as db:
            return self._failed(db, key, identity)

    def _failed(self, db: sqlite3.Connection, key: tuple[str, str, str], identity: str) -> bool:
        row = db.execute(
            "select identity from execution_failures "
            "where campaign=? and configuration=? and case_id=?",
            key,
        ).fetchone()
        if row and row[0] != identity:
            raise ValueError("Execution input changed")
        return row is not None

    def score(self, key: tuple[str, str, str], evaluator: str, labels: str, data: str) -> None:
        """Keep distinct evaluator and label revisions, rejecting conflicting results."""
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "insert or ignore into scores values (?,?,?,?,?,?)", (*key, evaluator, labels, data)
            )
            if db.execute(
                "select data from scores where campaign=? and configuration=? "
                "and case_id=? and evaluator=? and labels=?",
                (*key, evaluator, labels),
            ).fetchone() != (data,):
                raise ValueError("Evaluator returned conflicting scores")


class SQLiteBenchmarkStore:
    """Keeps campaigns and the outcome of each case in a SQLite file.

    Args:
        path: The database file. It is created if needed, with its parent folders.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as connection:
            tables = {
                r[0]
                for r in connection.execute("select name from sqlite_master where type='table'")
            }
            self.outputs = OutputArchive(self.path) if not tables or "outputs" in tables else None
            if self.outputs:
                connection.executescript(OUTPUT_SCHEMA)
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
        """Insert a campaign, or check that the stored one is identical.

        Raises:
            ValueError: If the stored campaign differs.
        """
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("INSERT OR IGNORE INTO campaigns VALUES (?,?,?,?,?,?)", campaign)
            recorded = connection.execute(
                "SELECT * FROM campaigns WHERE campaign_id=?", (campaign.campaign_id,)
            ).fetchone()
            if recorded != campaign:
                raise ValueError("campaign identity or configurations changed during resume")

    def reserve(self, campaign_id: str, configuration: str, case_id: str) -> CaseReservation:
        """Reserve a case, or return the outcome already stored for it."""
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
        """Store the encoded result of a reserved case."""
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute(
                "UPDATE outcomes SET status='completed',result=? "
                "WHERE campaign_id=? AND configuration=? AND case_id=?",
                (result, campaign_id, configuration, case_id),
            )

    def resolve(
        self, campaign_id: str, configuration: str, case_id: str, *, result: str | None
    ) -> None:
        """Settle an uncertain case.

        Args:
            campaign_id: Identifier of the campaign.
            configuration: Name of the configuration.
            case_id: Identifier of the case.
            result: The encoded result. None removes the reservation, so that the case runs
                again.

        Raises:
            ValueError: If the case is not uncertain.
        """
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("begin immediate")
            if (
                self.outputs
                and connection.execute(
                    "select 1 from outputs where campaign=? and configuration=? and case_id=?",
                    (campaign_id, configuration, case_id),
                ).fetchone()
            ):
                raise ValueError("Case already has a saved output")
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


class JournalRunStore:
    """Save workflow checkpoints in the operation journal under the same owner fence."""

    def __init__(self, session: Session):
        self.session = session

    def create(self, row: RunRecord) -> None:
        """Create the initial checkpoint."""
        with self.session.change("workflow", "created") as db:
            db.execute("insert into checkpoints values(?,?)", (self.session.key, encode(row)))

    def load(self, run_id: str) -> RunRecord:
        """Read the continuation of the current run."""
        with self.session.journal.transaction() as db:
            row = db.execute("select data from checkpoints where run=?", (run_id,)).fetchone()
        if not row or self.session.key != run_id:
            raise KeyError(run_id)
        return cast(RunRecord, json.loads(row[0]))

    def write(self, db: sqlite3.Connection, row: RunRecord, event: tuple[str, str] | None) -> None:
        """Commit a transition alongside an operation or control event."""
        if (
            row["run_id"] != self.session.key
            or not db.execute(
                "update checkpoints set data=? where run=?", (encode(row), self.session.key)
            ).rowcount
        ):
            raise KeyError(row["run_id"])
        if event:
            record = RunEvent(step_count=row["step_count"], tool=event[0], outcome=event[1])
            db.execute(
                "insert into transitions values (?,?,?)",
                (self.session.key, self.session.revision + 1, encode(record)),
            )

    def save(self, row: RunRecord, *, event: tuple[str, str] | None = None) -> None:
        """Persist a standalone workflow transition."""
        with self.session.change(*(event or ("workflow", row["status"]))) as db:
            self.write(db, row, event)

    def events(self, run_id: str) -> tuple[RunEvent, ...]:
        """Read workflow events in revision order."""
        with self.session.journal.transaction() as db:
            return tuple(
                json.loads(r[0])
                for r in db.execute(
                    "select data from transitions where run=? order by revision", (run_id,)
                )
            )

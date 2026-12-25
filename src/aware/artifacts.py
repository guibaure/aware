"""Store verified bytes before publishing references."""

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from aware.execution import Session, digest, require_same_inputs


@dataclass(frozen=True)
class ArtifactRef:
    """Identify immutable content in one run namespace."""

    owner: str
    sha256: str
    size: int


class Artifacts:
    """Coordinator-owned content addressed storage."""

    def __init__(self, root: Path):
        self.root = root

    def put(self, owner: str, data: bytes) -> ArtifactRef:
        """Publish after flushing the file and directory."""
        folder = self.root / digest(owner)
        folder.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha256(data).hexdigest()
        with NamedTemporaryFile(dir=folder, delete=False) as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name, folder / key)
        # The journal and its references live beside the store, so no higher folder matters.
        for directory in (folder, self.root, self.root.parent):
            fd = os.open(directory, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        return ArtifactRef(owner, key, len(data))

    def read(self, owner: str, ref: ArtifactRef) -> bytes:
        """Verify authorisation, size and digest."""
        if (
            owner != ref.owner
            or len(ref.sha256) != 64
            or any(c not in "0123456789abcdef" for c in ref.sha256)
        ):
            raise PermissionError
        data = (self.root / digest(owner) / ref.sha256).read_bytes()
        if len(data) != ref.size or hashlib.sha256(data).hexdigest() != ref.sha256:
            raise ValueError("Artifact mismatch")
        return data

    def adopt(
        self, run: Session, ref: ArtifactRef, depends: tuple[str, ...] | None = None
    ) -> ArtifactRef:
        """Give a run its own copy of an artifact of the run that it replaces.

        A rerun is an independent repetition: let it adopt inputs, never the reply of a model.

        Args:
            run: A rerun, or a run created by `Journal.fork`.
            ref: The artifact of the replaced run.
            depends: What the content depends on: "definition", "objective", "input" for the
                input of a client, or names of settings. They must not have changed. Omit it
                only if nothing has, as for a rerun.

        Raises:
            PermissionError: If `run` doesn't replace the owner of the artifact.
            ValueError: If a dependency has changed or is unknown.
        """
        copy = ArtifactRef(run.key, ref.sha256, ref.size)
        fields = (copy.owner, copy.sha256, copy.size)
        with run.journal.transaction() as db:
            require_same_inputs(db, run.key, ref.owner, depends)
            adopted = db.execute(
                "select 1 from artifacts where owner=? and sha=? and size=?", fields
            ).fetchone()
        data = self.read(ref.owner, ref)
        if adopted:
            return copy
        # The bytes are durable before the reference is, and only the current owner copies them.
        with run.change("artifacts", "adopted:" + copy.sha256) as db:
            self.put(run.key, data)
            db.execute("insert or ignore into artifacts values(?,?,?)", fields)
        return copy

"""Store verified bytes before publishing references."""

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from aware.execution import digest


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
        fd = os.open(folder, os.O_RDONLY)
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

import os
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from aware import Journal
from aware.control import Control
from aware.execution import OperationContext
from aware.sandbox import Sandbox
from tests.objectives import RULES


@pytest.mark.parametrize("failure", ["replace", 1, 2, 3, 4])
def test_artifact_failure_and_retry(tmp_path, monkeypatch, failure):
    journal = Journal(tmp_path / "db", RULES)
    control = Control(journal, {}, 5)
    body = {"data": "YWJj"}
    sync = os.fsync
    count = 0

    def fsync(fd):
        nonlocal count
        count += 1
        if count == failure:
            raise OSError("flush failed")
        sync(fd)

    with monkeypatch.context() as patch:
        if failure == "replace":
            patch.setattr(os, "replace", MagicMock(side_effect=OSError("replace failed")))
        else:
            patch.setattr(os, "fsync", fsync)
        with journal.transaction() as db, pytest.raises(OSError):
            control.artifact(db, "/artifacts/put", "job", body)
    with journal.transaction() as db:
        assert db.execute("select * from artifacts").fetchall() == []
        ref = control.artifact(db, "/artifacts/put", "job", body)
        assert control.artifact(db, "/artifacts/read", "job", {"ref": ref}) == body


def test_delete_timeout_still_unmounts(tmp_path, monkeypatch):
    (tmp_path / "tool").touch()
    monkeypatch.setattr("shutil.which", lambda name: "/bin/runsc")
    monkeypatch.setattr(os.path, "ismount", lambda path: path.name == "null-netns")
    process = MagicMock()
    process.stdout.read.return_value = b"{}"
    process.wait.return_value = 0
    process.poll.return_value = 0
    popen = MagicMock()
    popen.return_value.__enter__.return_value = process
    monkeypatch.setattr(subprocess, "Popen", popen)
    run = MagicMock(side_effect=[subprocess.TimeoutExpired("delete", 5), None])
    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(subprocess.TimeoutExpired):
        Sandbox(tmp_path)(OperationContext("job", "tool", "attempt", 0, {}))
    bundle = Path(popen.call_args.args[0][-2])
    assert "delete" in run.call_args_list[0].args[0]
    run.assert_called_with(["umount", str(bundle / "state" / "null-netns")], check=True, timeout=5)

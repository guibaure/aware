"""Optional Linux gVisor executor for a trusted, operator-provisioned tool image."""

import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Timer
from uuid import uuid4

from aware.execution import OperationContext, OperationResult, encode


class Sandbox:
    """Run /tool in a dedicated minimal root filesystem with no host mounts.

    Args:
        rootfs: Operator-owned image directory containing an executable /tool.
        timeout: Maximum seconds per attempt.
    """

    def __init__(self, rootfs: Path, timeout: int = 30):
        self.binary = shutil.which("runsc")
        self.root = rootfs.resolve()
        if not self.binary:
            raise RuntimeError("gVisor required")
        if self.root == Path("/") or not (self.root / "tool").is_file() or timeout < 1:
            raise ValueError("Invalid sandbox profile")
        self.timeout = timeout

    def __call__(self, op: OperationContext) -> OperationResult:
        """Accept JSON on stdin and return bounded JSON from stdout."""
        if not self.binary:
            raise RuntimeError("gVisor required")
        spec = {
            "ociVersion": "1.0.2",
            "root": {"path": str(self.root), "readonly": True},
            "process": {
                "args": ["/tool"],
                "cwd": "/",
                "user": {"uid": 65534, "gid": 65534},
                "env": [],
                "noNewPrivileges": True,
                "capabilities": {},
                "rlimits": [
                    {"type": k, "hard": v, "soft": v}
                    for k, v in (
                        ("RLIMIT_FSIZE", 1048576),
                        ("RLIMIT_CPU", self.timeout),
                        ("RLIMIT_NOFILE", 32),
                    )
                ],
            },
            "mounts": [],
            "linux": {
                "namespaces": [{"type": t} for t in ("pid", "mount", "network", "ipc", "uts")],
                "resources": {
                    "memory": {"limit": 268435456},
                    "pids": {"limit": 32},
                    "cpu": {"quota": 100000, "period": 100000},
                },
            },
        }
        with TemporaryDirectory() as folder:
            bundle = Path(folder)
            (bundle / "config.json").write_text(encode(spec))
            name = uuid4().hex
            cmd = [
                self.binary,
                "--root=" + str(bundle / "state"),
                "--network=none",
                "--rootless=true",
            ]
            with (bundle / "input").open("w+b") as source:
                source.write(encode(op.inputs).encode())
                source.seek(0)
                try:
                    with subprocess.Popen(  # noqa: S603
                        [*cmd, "run", "--bundle", folder, name],
                        stdin=source,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                        env={},
                    ) as process:

                        def stop() -> None:
                            try:
                                subprocess.run(  # noqa: S603
                                    [*cmd, "kill", name, "KILL"],
                                    timeout=3,
                                    env={},
                                    stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL,
                                )
                                process.wait(3)
                            except subprocess.TimeoutExpired:
                                process.kill()

                        timer = Timer(self.timeout, stop)
                        timer.start()
                        try:
                            if process.stdout is None:
                                raise RuntimeError("Missing sandbox output")
                            data = process.stdout.read(1048577)
                            if len(data) > 1048576:
                                raise ValueError("Output limit")
                            if process.wait():
                                raise RuntimeError("Sandbox failed or timed out")
                        finally:
                            timer.cancel()
                            timer.join()
                            if process.poll() is None:
                                stop()
                    return OperationResult(json.loads(data), {})
                finally:
                    try:
                        subprocess.run(  # noqa: S603
                            [*cmd, "delete", "--force", name],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=5,
                            env={},
                        )
                    finally:
                        # A privileged runsc can leave a mount blocking folder removal.
                        mount = bundle / "state" / "null-netns"
                        if os.path.ismount(mount):
                            subprocess.run(  # noqa: S603
                                ["umount", str(mount)],  # noqa: S607
                                check=True,
                                timeout=5,
                            )

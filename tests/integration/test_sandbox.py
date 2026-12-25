"""Exercise the optional Linux profile with a disposable static tool."""

import shutil
import subprocess

import pytest

from aware import OperationContext
from aware.sandbox import Sandbox

SOURCE = r"""
#include <sys/socket.h>
#include <arpa/inet.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
int main(void) {
    int mode = getchar();
    if (mode == '1') {for (;;) putchar('x');}
    if (mode == '2') {for (;;) {}}
    if (mode == '3') {for (;;) memset(malloc(1 << 20), 1, 1 << 20);}
    if (mode == '4') {for (;;) if (fork() == 0) pause();}
    if (getenv("HOST_SECRET") || !access("/etc/passwd",F_OK)
        || !access("/var/run/docker.sock", F_OK) || !access("/tool",W_OK)) return 3;
    int fd = socket(AF_INET, SOCK_DGRAM, 0);
    struct sockaddr_in dest = {.sin_family=AF_INET, .sin_port=htons(9)};
    inet_pton(AF_INET,"192.0.2.1",&dest.sin_addr);
    if (fd >= 0 && connect(fd,(struct sockaddr *)&dest,sizeof(dest)) == 0) return 4;
    puts("true");
    return 0;
}
"""


def test_isolated_tool(monkeypatch, tmp_path):
    compiler = shutil.which("gcc")
    if not compiler or not shutil.which("runsc"):
        pytest.skip("Optional gVisor profile requires runsc and a static C compiler")
    root = tmp_path / "image"
    root.mkdir()
    tool = root / "tool"
    subprocess.run(
        [compiler, "-static", "-x", "c", "-o", str(tool), "-"], input=SOURCE.encode(), check=True
    )
    root.chmod(0o755)
    tool.chmod(0o755)
    monkeypatch.setenv("HOST_SECRET", "sentinel")
    sandbox = Sandbox(root, 3)

    def run(mode):
        return sandbox(OperationContext("a", "b", "c", 1, mode))

    assert run(0).raw is True
    with pytest.raises(ValueError, match="Output limit"):
        run(1)
    for mode in (2, 3, 4):
        with pytest.raises(RuntimeError, match="failed or timed out"):
            run(mode)

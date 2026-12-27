"""Cross-platform safe subprocess isolation and process-tree cleanup utilities."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from collections.abc import Sequence
from typing import Any

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)


def subprocess_kwargs(*, cancellable: bool = True) -> dict[str, Any]:
    """Return cross-platform subprocess isolation kwargs.

    On Windows, suppresses console popups via ``CREATE_NO_WINDOW``.
    On POSIX, every cancellable child runs in its own session/process group so
    ``os.killpg`` can never signal the host GUI process group.
    """
    if os.name == "nt":
        return {"creationflags": CREATE_NO_WINDOW}
    if cancellable:
        return {"start_new_session": True}
    return {}


def terminate_process_tree(proc: Any, *, kill: bool = False) -> None:
    """Terminate or forcefully kill a subprocess and its full process tree safely."""
    if proc is None:
        return
    pid = getattr(proc, "pid", None)
    if sys.platform != "win32":
        if isinstance(pid, int) and pid > 0:
            try:
                pgid = os.getpgid(pid)
                host_pgid = os.getpgrp()
                if pgid != host_pgid:
                    os.killpg(pgid, signal.SIGKILL if kill else signal.SIGTERM)
                    return
            except Exception:
                pass
    elif kill and isinstance(pid, int) and pid > 0:
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3.0,
                **subprocess_kwargs(cancellable=False),
            )
            return
        except Exception:
            pass
    try:
        if kill:
            proc.kill()
        else:
            proc.terminate()
    except Exception:
        pass


def kill_process_now(proc: Any, *, wait_timeout: float = 1.0) -> None:
    """Immediately kill a read-only subprocess without waiting for graceful exit."""
    if proc is None:
        return
    if proc.poll() is None:
        terminate_process_tree(proc, kill=True)
    try:
        proc.wait(timeout=wait_timeout)
    except Exception:
        pass


def stop_processes(procs: Sequence[Any], *, timeout: float = 2.0) -> None:
    """Gracefully terminate processes, escalating to process-tree kill on timeout."""
    for proc in procs:
        if proc is not None and proc.poll() is None:
            terminate_process_tree(proc, kill=False)
    for proc in procs:
        if proc is not None:
            try:
                proc.wait(timeout=timeout)
            except Exception:
                terminate_process_tree(proc, kill=True)
                try:
                    proc.wait(timeout=1.0)
                except Exception:
                    pass

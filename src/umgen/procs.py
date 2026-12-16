"""Process helpers that behave the same on Linux, macOS and Windows."""
from __future__ import annotations

import multiprocessing
import os
import signal
import subprocess
import sys
import time


def pool_context():
    """A multiprocessing context for worker pools.

    ``fork`` where the platform has it (Linux: fastest, and what the tests have always used), ``spawn``
    elsewhere (Windows has no fork; macOS defaults to spawn). ``UMGEN_MP_START=spawn`` forces spawn, so the
    Windows code path can be exercised on Linux.
    """
    wanted = os.environ.get("UMGEN_MP_START", "").strip()
    methods = multiprocessing.get_all_start_methods()
    if wanted in methods:
        return multiprocessing.get_context(wanted)
    return multiprocessing.get_context("fork" if "fork" in methods and sys.platform.startswith("linux") else "spawn")


def popen_group_kwargs() -> dict:
    """Keyword arguments for :class:`subprocess.Popen` that put the child in its own process group,
    so that :func:`stop_tree` can stop it together with the worker processes it starts."""
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def stop_tree(proc: subprocess.Popen, grace: float = 15.0) -> None:
    """Stop a child started with :func:`popen_group_kwargs` and everything it started.

    POSIX: SIGINT first (umgen saves its checkpoint and shuts its workers down), SIGTERM after ``grace``
    seconds, SIGKILL after twice that. Windows: ``taskkill /T /F`` on the tree.
    """
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, check=False)
        try:
            proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            proc.kill()
        return
    try:
        pgid = os.getpgid(proc.pid)
    except ProcessLookupError:
        return
    for sig, wait in ((signal.SIGINT, grace), (signal.SIGTERM, grace), (signal.SIGKILL, 5.0)):
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            return
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                try:   # workers may outlive the leader for a moment
                    os.killpg(pgid, 0)
                except ProcessLookupError:
                    return
            time.sleep(0.2)

"""Machine-readable progress lines for the local server (``umgen serve``).

When the environment variable ``UMGEN_PROGRESS`` is ``1``, :func:`emit` writes one line to standard
error for each step it is told about::

    @@umgen {"stage": "relax", "done": 25, "total": 300}

The server reads these lines from the job's output to draw the progress bars on the page. Without the
variable nothing is written, so the command line looks the same as before. Lines for the same stage
are thrown away when they come faster than twice a second, except the first and the last.
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any

PREFIX = "@@umgen "
_last: dict[str, float] = {}


def enabled() -> bool:
    return os.environ.get("UMGEN_PROGRESS") == "1"


def emit(stage: str, done: int | None = None, total: int | None = None, note: str | None = None,
         **extra: Any) -> None:
    """Report that ``stage`` has reached ``done`` of ``total`` (either may be None: a stage with no count)."""
    if not enabled():
        return
    now = time.monotonic()
    finished = done is not None and total is not None and done >= total
    if done not in (None, 0) and not finished and now - _last.get(stage, 0.0) < 0.5:
        return
    _last[stage] = now
    record: dict[str, Any] = {"stage": stage}
    if done is not None:
        record["done"] = int(done)
    if total is not None:
        record["total"] = int(total)
    if note:
        record["note"] = str(note)[:300]
    record.update({k: v for k, v in extra.items() if v is not None})
    try:
        sys.stderr.write(PREFIX + json.dumps(record, default=str) + "\n")
        sys.stderr.flush()
    except (OSError, ValueError):   # a closed pipe must never stop a run
        pass


def parse(line: str) -> dict[str, Any] | None:
    """The record of a progress line, or None for any other line."""
    at = line.find(PREFIX)
    if at < 0:
        return None
    try:
        record = json.loads(line[at + len(PREFIX):])
    except ValueError:
        return None
    return record if isinstance(record, dict) and isinstance(record.get("stage"), str) else None

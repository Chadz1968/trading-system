"""
Run state: how scheduler.py and control_screen.py know about each other.

Three small files in this folder, none of which hold keys or trades:
  scheduler.lock         held by the running scheduler, so a second can't start.
                         Windows lets go of it even if the scheduler crashes.
  scheduler_status.json  when it started and when it last checked the time
  scheduler_stop.json    written by the control screen to ask it to stop

The scheduler stops itself when asked. Nothing here ever force-closes a program,
so it can't be cut off between sending an order and saving it.
"""

import json
import os
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCK_FILE = HERE / "scheduler.lock"
STATUS_FILE = HERE / "scheduler_status.json"
STOP_FILE = HERE / "scheduler_stop.json"


def _try_lock():
    """Return the open lock file, or None if another program holds it."""
    handle = open(LOCK_FILE, "a+b")
    try:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    return handle


def claim(wait: float = 3.0):
    """Take the lock and keep it until the returned file is closed. None if taken."""
    # The control screen holds the lock for an instant when it looks, so try a few times.
    deadline = time.monotonic() + wait
    while (handle := _try_lock()) is None and time.monotonic() < deadline:
        time.sleep(0.1)
    return handle


def is_running() -> bool:
    handle = _try_lock()
    if handle is None:
        return True
    handle.close()
    return False


def _write(path: Path, data: dict) -> bool:
    spare = path.with_suffix(".tmp")
    for _ in range(5):
        try:
            spare.write_text(json.dumps(data), encoding="utf-8")
            os.replace(spare, path)
            return True
        except OSError:       # Windows refuses while another program is reading it
            time.sleep(0.05)
    return False


def _read(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def write_status(run_id: str, started: str, last_check: str) -> None:
    _write(STATUS_FILE, {"run_id": run_id, "started": started, "last_check": last_check})


def read_status() -> dict:
    return _read(STATUS_FILE)


def ask_to_stop() -> bool:
    """Ask the scheduler that is running now to stop. False if that wasn't possible."""
    run_id = read_status().get("run_id")
    return bool(run_id) and _write(STOP_FILE, {"run_id": run_id})


def stop_asked(run_id: str) -> bool:
    # Matching the run means an old request can never stop a newer scheduler.
    return bool(run_id) and _read(STOP_FILE).get("run_id") == run_id

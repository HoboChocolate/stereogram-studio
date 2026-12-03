"""Leave a trail, so a freeze can be diagnosed after the fact.

Nothing here changes behaviour; it only records. Two mechanisms:

* a timestamped log, flushed on every line, so whatever was happening at the
  moment of a freeze is already on disk rather than sitting in a buffer that
  dies with the process;
* a watchdog built on `faulthandler.dump_traceback_later`. The interface
  re-arms it a few times a second, so if the GUI thread ever stops responding
  the timer fires from a separate thread and dumps the stacks of *every*
  thread into the log. That works even when the process is wedged, which is
  exactly when an ordinary log tells you nothing.
"""
from __future__ import annotations

import datetime as _dt
import faulthandler
import os
import platform
import sys
import threading

_log = None
_lock = threading.Lock()
_watchdog_armed = False

LOG_DIR = os.path.join(os.path.expanduser("~"), ".cache", "stereogram-studio")
LOG_PATH = os.path.join(LOG_DIR, "session.log")


def _rss_mb() -> float:
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return float("nan")


def _available_mb() -> float:
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return float("nan")


def note(message: str) -> None:
    """One timestamped line, flushed immediately."""
    if _log is None:
        return
    stamp = _dt.datetime.now().strftime("%H:%M:%S.%f")[:-3]
    thread = threading.current_thread().name
    try:
        with _lock:
            _log.write(f"{stamp} [{thread:<16}] rss={_rss_mb():7.1f}MB "
                       f"avail={_available_mb():8.1f}MB  {message}\n")
            _log.flush()
            os.fsync(_log.fileno())
    except Exception:
        pass


def start() -> str:
    """Open the log and install the crash handler. Returns the log path."""
    global _log
    if _log is not None:
        return LOG_PATH
    os.makedirs(LOG_DIR, exist_ok=True)
    # Keep one previous run for comparison, then start fresh.
    try:
        if os.path.exists(LOG_PATH):
            os.replace(LOG_PATH, LOG_PATH + ".1")
    except Exception:
        pass
    _log = open(LOG_PATH, "w", buffering=1)

    # A segfault writes its stacks straight into this file.
    try:
        faulthandler.enable(file=_log, all_threads=True)
    except Exception:
        pass

    note("=== Stereogram Studio starting ===")
    note(f"python {sys.version.split()[0]}  {platform.platform()}")
    try:
        import cv2
        note(f"opencv {cv2.__version__}  threads={cv2.getNumThreads()} "
             f"cpus={os.cpu_count()}")
    except Exception:
        pass
    try:
        import PySide6
        from PySide6.QtCore import qVersion
        note(f"PySide6 {PySide6.__version__}  Qt {qVersion()}")
    except Exception:
        pass
    for var in ("XDG_SESSION_TYPE", "XDG_CURRENT_DESKTOP", "QT_QPA_PLATFORM",
                "QT_QPA_PLATFORMTHEME", "WAYLAND_DISPLAY", "DISPLAY"):
        note(f"env {var}={os.environ.get(var, '(unset)')}")
    return LOG_PATH


def arm_watchdog(seconds: float = 12.0) -> None:
    """(Re)start the hang timer. Call this regularly from the GUI thread."""
    global _watchdog_armed
    if _log is None:
        return
    try:
        faulthandler.dump_traceback_later(float(seconds), repeat=False,
                                          file=_log, exit=False)
        _watchdog_armed = True
    except Exception:
        pass


def stop_watchdog() -> None:
    if _watchdog_armed:
        try:
            faulthandler.cancel_dump_traceback_later()
        except Exception:
            pass


class Stage:
    """Context manager that logs how long a step took.

    Used around anything that could plausibly be where a freeze happens, so
    the log shows both that it started and whether it ever finished.
    """

    def __init__(self, what: str):
        self.what = what

    def __enter__(self):
        import time
        self.t0 = time.time()
        note(f"BEGIN {self.what}")
        return self

    def __exit__(self, exc_type, exc, tb):
        import time
        took = time.time() - self.t0
        if exc_type is None:
            note(f"END   {self.what}  ({took:.2f}s)")
        else:
            note(f"FAIL  {self.what}  ({took:.2f}s)  {exc_type.__name__}: {exc}")
        return False

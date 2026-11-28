"""Session folders and the Telemetry facade that sim_bridge talks to.

`Telemetry` owns the bus, the optional session folder + writer and the optional robot observer.
It exists only with --record; otherwise sim_bridge keeps `tel = None` and every hook is
skipped.
"""
import json
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from telemetry import clock
from telemetry.bus import TelemetryBus
from telemetry.records import EventRecord
from telemetry.writer import SessionWriter

SCHEMA_VERSION = 1
REPO_ROOT = Path(__file__).resolve().parents[2]


class ConsentError(ValueError):
    pass


def git_info(root=REPO_ROOT):
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True,
                                  timeout=5).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    sha = run("rev-parse", "HEAD")
    dirty = bool(run("status", "--porcelain", "--untracked-files=no"))
    return {"sha": sha or None, "dirty": dirty if sha else None}


def versions():
    out = {"python": platform.python_version()}
    for name, module in (("numpy", "numpy"), ("opencv", "cv2"), ("mediapipe", "mediapipe"),
                         ("xarm_sdk", "xarm.version")):
        try:
            mod = __import__(module, fromlist=["x"])
            out[name] = getattr(mod, "__version__", None) or getattr(mod, "version", None)
        except Exception:
            out[name] = None
    return out


def session_dir_name(tag=None, when=None):
    when = when or datetime.now(timezone.utc)
    stamp = when.strftime("%Y%m%d-%H%M%SZ")
    clean = re.sub(r"[^A-Za-z0-9_-]+", "-", tag).strip("-") if tag else ""
    return f"{stamp}_{clean}" if clean else stamp


def validate_privacy(record_video, consent):
    """--record-video (Corte B) records the operator's face and needs written consent."""
    if record_video and not consent:
        raise ConsentError("--record-video records camera images of a person and needs --consent "
                           "(written consent from the operator)")


class Session:
    """A folder under sessions/ with session.json and the CSV files."""

    def __init__(self, root, tag=None, meta=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        base = session_dir_name(tag)
        path = self.root / base
        n = 1
        while path.exists():
            n += 1
            path = self.root / f"{base}-{n}"
        path.mkdir()
        self.path = path
        self.meta = {
            "schema_version": SCHEMA_VERSION,
            "id": path.name,
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "clock_anchor": clock.anchor(),
            "git": git_info(),
            "versions": versions(),
            "platform": {"system": platform.system(), "release": platform.release(),
                         "machine": platform.machine(), "python": sys.version.split()[0]},
            "units": {"length": "mm", "angle": "deg", "time": "ns (perf_counter_ns)",
                      "world_landmarks": "m, MediaPipe world (origin between the hips)"},
        }
        self.meta.update(meta or {})
        self.write_meta()

    def update(self, **values):
        self.meta.update(values)

    def write_meta(self, attempts=5):
        text = json.dumps(self.meta, indent=2, sort_keys=True, default=str) + "\n"
        tmp, target = self.path / "session.json.tmp", self.path / "session.json"
        tmp.write_text(text, encoding="utf-8")
        for _ in range(attempts):
            try:
                tmp.replace(target)
                return
            except PermissionError:  # Windows: another process (antivirus, a viewer) holds it
                time.sleep(0.05)
        target.write_text(text, encoding="utf-8")  # not atomic, but the data is not lost
        try:
            tmp.unlink()
        except OSError:
            pass


class Telemetry:
    """Facade used by sim_bridge. All methods are cheap and never raise into the control path."""

    def __init__(self, record=False, root="sessions", tag=None, meta=None):
        self.bus = TelemetryBus(record=record)
        self.session = Session(root, tag, meta) if record else None
        self.writer = SessionWriter(self.bus, self.session.path).start() if record else None
        self.observer = None
        self.frame_idx = 0
        self.closed = False
        self.close_errors = []
        self.bus.event("session_start", id=self.session.meta["id"] if self.session else None)

    @property
    def recording(self):
        return self.session is not None

    def attach_observer(self, observer):
        self.observer = observer
        observer.start()

    def _step(self, label, action):
        """One close step: a failure (disk full, a locked file) is recorded, never raised, so
        the remaining steps still run and session.json says what went wrong."""
        try:
            action()
        except Exception as exc:
            self.close_errors.append(f"{label}: {exc!r}")
            print(f"[telemetry] {label} failed: {exc!r}", flush=True)

    def close(self):
        """Stop the observer, write session_stop as the last row, close the files, finalise
        session.json. Never raises."""
        if self.closed:
            return
        self.closed = True
        if self.observer is not None:
            self._step("stop observer", self.observer.stop)
            if self.session is not None:
                self._step("observer summary",
                           lambda: self.session.update(robot=self.observer.summary()))
        if self.writer is None:
            self._step("session_stop", lambda: self.bus.event("session_stop",
                                                              drops=self.bus.drop_counts()))
            return

        def session_stop():
            return EventRecord(clock.now_ns(), "session_stop",
                               json.dumps({"drops": self.bus.drop_counts()}, sort_keys=True))

        self._step("close writer", lambda: self.writer.close(final=session_stop))
        self.session.update(
            stopped_utc=datetime.now(timezone.utc).isoformat(),
            rows=dict(self.writer.rows), drops=self.bus.drop_counts(),
            writer_error=self.writer.error, close_errors=list(self.close_errors))
        self._step("write session.json", self.session.write_meta)

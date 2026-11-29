"""Telemetry failure handling (review H1, H2.3, M3, L7): closing never raises, session_stop is the
last row, the safety events are never dropped, missing values are empty cells."""
import csv
import json
import sys

import pytest

import sim_bridge
from telemetry import clock
from telemetry.bus import TelemetryBus
from telemetry.records import EventRecord, RobotFastRecord, ServoTickRecord
from telemetry.session import Session, Telemetry
from telemetry.writer import SessionWriter
from test_session_e2e import _run


class FailingClose:
    """A CSV handle whose final flush fails, like a full disk."""

    def __init__(self, real):
        self.real = real
        self.closed = False

    def __getattr__(self, name):
        return getattr(self.real, name)

    def close(self):
        self.real.close()
        raise OSError(28, "No space left on device")


def kinds(path):
    with open(path / "events.csv", newline="", encoding="utf-8") as fh:
        return [r["kind"] for r in csv.DictReader(fh)]


def test_a_full_disk_at_close_is_recorded_not_raised(tmp_path):
    tel = Telemetry(record=True, root=tmp_path)
    tel.writer.files["frames"] = FailingClose(tel.writer.files["frames"])
    tel.close()  # must not raise
    others = [h for name, h in tel.writer.files.items() if name != "frames"]
    assert all(h.closed for h in others)
    meta = json.loads((tel.session.path / "session.json").read_text(encoding="utf-8"))
    assert meta["stopped_utc"] and "No space left" in meta["writer_error"]


def test_any_failing_close_step_is_kept_in_session_json(tmp_path, monkeypatch):
    tel = Telemetry(record=True, root=tmp_path)

    class BadObserver:
        def stop(self):
            raise RuntimeError("socket gone")

        def summary(self):
            return {}

    tel.observer = BadObserver()
    tel.close()
    meta = json.loads((tel.session.path / "session.json").read_text(encoding="utf-8"))
    assert any("stop observer" in e for e in meta["close_errors"])
    assert kinds(tel.session.path)[-1] == "session_stop"


def test_session_json_survives_a_locked_file(tmp_path, monkeypatch):
    session = Session(tmp_path, "locked")
    session.update(rows={"frames": 3})

    def locked(self, target):
        raise PermissionError("in use by another process")

    monkeypatch.setattr(type(session.path / "x"), "replace", locked)
    session.write_meta(attempts=2)
    meta = json.loads((session.path / "session.json").read_text(encoding="utf-8"))
    assert meta["rows"] == {"frames": 3}


def test_run_survives_a_telemetry_close_that_raises(monkeypatch, tmp_path, capsys):
    def boom(self):
        raise OSError("disk gone")

    monkeypatch.setattr(Telemetry, "close", boom)
    _run(monkeypatch, ["--dry-run", "--record", "--sessions-dir", str(tmp_path)])
    assert "[telemetry] close failed" in capsys.readouterr().out


def test_no_session_folder_when_the_camera_does_not_open(monkeypatch, tmp_path):
    class Closed:
        def isOpened(self):
            return False

        def release(self):
            pass

        def describe(self):
            return {}

    monkeypatch.setattr(sim_bridge, "FrameSource", lambda *a, **k: Closed())
    monkeypatch.setattr(sim_bridge.cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(sys, "argv", ["sim_bridge.py", "--dry-run", "--record", "--sessions-dir",
                                      str(tmp_path)])
    with pytest.raises(RuntimeError):
        sim_bridge.run(sim_bridge.parse_args())
    assert list(tmp_path.iterdir()) == []


def test_session_stop_is_the_last_row_even_after_drops(tmp_path):
    bus = TelemetryBus(queue_size=10)
    writer = SessionWriter(bus, tmp_path)  # not started: everything waits in the queues
    for i in range(50):
        bus.put(ServoTickRecord(tick_idx=i))
    writer.close(final=lambda: EventRecord(clock.now_ns(), "session_stop", "{}"))
    rows = kinds(tmp_path)
    assert "drops" in rows and rows[-1] == "session_stop"


def test_safety_events_are_never_dropped_when_every_queue_is_full(tmp_path):
    bus = TelemetryBus(queue_size=5, event_queue_size=5)
    for i in range(100):
        bus.put(RobotFastRecord(t_recv_ns=i))
        bus.event("state_change", value=i)
    bus.event("halted", halt_id=1)
    bus.event("reenable", ok=True, halt_id=1)
    assert bus.drops["events"] == 95 and bus.drops["robot_fast"] == 95
    writer = SessionWriter(bus, tmp_path)
    writer.close()
    rows = kinds(tmp_path)
    assert "halted" in rows and "reenable" in rows


def test_events_are_written_before_a_backlog_of_rows(tmp_path):
    bus = TelemetryBus()
    for i in range(5000):
        bus.put(RobotFastRecord(t_recv_ns=i))
    bus.event("halted", halt_id=1)
    writer = SessionWriter(bus, tmp_path)
    writer._drain_events()
    assert writer.rows["events"] == 1 and writer.rows["robot_fast"] == 0
    writer.close()


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_numbers_are_empty_cells(value):
    row = RobotFastRecord(t_recv_ns=1, tcp=[value] * 6).row()
    assert row[RobotFastRecord.COLUMNS.index("tcp_x")] == ""

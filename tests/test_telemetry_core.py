import csv
import json

import cv2
import numpy as np
import pytest

from sources import FrameSource, parse_source
from telemetry import clock
from telemetry.bus import TelemetryBus
from telemetry.records import (EventRecord, FrameRecord, RECORD_TYPES, RobotFastRecord,
                               RobotRichRecord, ServoTickRecord)
from telemetry.session import ConsentError, Session, Telemetry, session_dir_name, validate_privacy
from telemetry.writer import SessionWriter


def test_columns_match_row_length_for_every_record():
    for record_type in RECORD_TYPES:
        record = record_type()
        assert len(record.row()) == len(record_type.COLUMNS), record_type.__name__
        assert len(set(record_type.COLUMNS)) == len(record_type.COLUMNS)


def test_documented_column_names():
    assert RobotFastRecord.COLUMNS[5:11] == ("j1", "j2", "j3", "j4", "j5", "j6")
    assert RobotFastRecord.COLUMNS[-6:] == ("tau1", "tau2", "tau3", "tau4", "tau5", "tau6")
    assert "commanded_z" in FrameRecord.COLUMNS and "lhand_yaw" in FrameRecord.COLUMNS
    assert ServoTickRecord.COLUMNS[7:13] == ("cmd_x", "cmd_y", "cmd_z", "cmd_roll", "cmd_pitch", "cmd_yaw")
    assert "temp_j1" in RobotRichRecord.COLUMNS


def test_none_is_an_empty_cell_not_zero():
    row = FrameRecord(frame_idx=3).row()
    assert row[0] == 3 and row[1] == "" and "" in row


def test_bus_put_never_blocks_and_counts_drops():
    bus = TelemetryBus(queue_size=5)
    for i in range(12):
        bus.put(FrameRecord(frame_idx=i))
    assert bus.queue.qsize() == 5
    assert bus.drops["frames"] == 7
    assert bus.counts["frames"] == 12
    assert len(bus.recent("frames")) == 12  # the UI ring still sees everything


def test_bus_without_recording_keeps_only_rings():
    bus = TelemetryBus(record=False)
    bus.put(FrameRecord(frame_idx=1))
    assert bus.queue is None and bus.recent("frames")[0].frame_idx == 1


def test_bus_has_no_image_path():
    """Camera frames must never share the row queue (review H1): Corte A has no image path."""
    assert not hasattr(TelemetryBus(), "put_image")


def test_bus_counts_are_exact_with_concurrent_producers():
    import threading

    bus = TelemetryBus(queue_size=100)

    def produce():
        for i in range(5000):
            bus.put(FrameRecord(frame_idx=i))

    threads = [threading.Thread(target=produce) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert bus.counts["frames"] == 20000
    assert bus.drops["frames"] == 20000 - 100


def test_recent_survives_concurrent_appends():
    import threading

    bus = TelemetryBus(record=False)
    stop = threading.Event()

    def produce():
        i = 0
        while not stop.is_set():
            bus.put(FrameRecord(frame_idx=i))
            i += 1

    t = threading.Thread(target=produce)
    t.start()
    try:
        for _ in range(2000):
            bus.recent("frames", 50)
            bus.recent("frames")
    finally:
        stop.set()
        t.join()


def test_writer_writes_headers_rows_and_closes_cleanly(tmp_path):
    bus = TelemetryBus()
    writer = SessionWriter(bus, tmp_path).start()
    for i in range(50):
        bus.put(ServoTickRecord(tick_idx=i, t_send_start_ns=clock.now_ns()))
    bus.event("halted", halt_id=1)
    writer.close()
    writer.close()  # idempotent
    with open(tmp_path / "servo.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert tuple(rows[0]) == ServoTickRecord.COLUMNS
    assert [int(r[0]) for r in rows[1:]] == list(range(50))
    events = (tmp_path / "events.csv").read_text(encoding="utf-8")
    assert "halted" in events
    for record_type in RECORD_TYPES:
        assert (tmp_path / f"{record_type.STREAM}.csv").exists()


def test_writer_reports_drops_as_event(tmp_path, monkeypatch):
    import telemetry.writer as writer_mod

    monkeypatch.setattr(writer_mod, "DROP_REPORT_S", 0.0)
    bus = TelemetryBus(queue_size=2)
    writer = SessionWriter(bus, tmp_path)
    for i in range(10):
        bus.put(FrameRecord(frame_idx=i))
    writer._report_drops()
    writer.close()
    with open(tmp_path / "events.csv", encoding="utf-8") as fh:
        events = list(csv.reader(fh))
    drops = [e for e in events if e[1] == "drops"]
    assert drops and json.loads(drops[0][2])["frames"] == 8


def test_timestamps_are_monotonic_ns():
    stamps = [clock.now_ns() for _ in range(1000)]
    assert stamps == sorted(stamps) and isinstance(stamps[0], int)
    anchor = clock.anchor()
    assert anchor["skew_ns"] >= 0 and anchor["utc_ns"] > 1_600_000_000 * 10**9


def test_session_json_is_valid_and_records_consent(tmp_path):
    session = Session(tmp_path, tag="lab day/1", meta={"consent": False, "operator": "op-07"})
    meta = json.loads((session.path / "session.json").read_text(encoding="utf-8"))
    assert meta["consent"] is False and meta["operator"] == "op-07"
    assert meta["schema_version"] == 1 and "perf_ns" in meta["clock_anchor"]
    assert set(meta["git"]) == {"sha", "dirty"} and meta["versions"]["python"]
    assert session.path.name.endswith("_lab-day-1")
    again = Session(tmp_path, tag="lab day/1")
    assert again.path != session.path


def test_session_dir_name_format():
    from datetime import datetime, timezone

    when = datetime(2026, 11, 23, 18, 5, 9, tzinfo=timezone.utc)
    assert session_dir_name("p1", when) == "20261123-180509Z_p1"
    assert session_dir_name(None, when) == "20261123-180509Z"


def test_record_video_requires_consent():
    with pytest.raises(ConsentError):
        validate_privacy(record_video=True, consent=False)
    validate_privacy(record_video=True, consent=True)
    validate_privacy(record_video=False, consent=False)


def test_writer_does_not_close_files_under_a_live_thread(tmp_path, monkeypatch):
    bus = TelemetryBus()
    writer = SessionWriter(bus, tmp_path)
    monkeypatch.setattr(writer.thread, "is_alive", lambda: True)
    monkeypatch.setattr(writer.thread, "join", lambda timeout=None: None)
    writer.close(timeout=0.01)
    assert "did not stop" in writer.error
    assert not any(h.closed for h in writer.files.values())
    for h in writer.files.values():
        h.close()


def test_writer_records_flush_errors(tmp_path):
    bus = TelemetryBus()
    writer = SessionWriter(bus, tmp_path)

    class Broken:
        closed = False

        def flush(self):
            raise OSError("disk full")

        def close(self):
            self.closed = True

    real = writer.files["events"]
    writer.files["events"] = Broken()
    writer._flush()
    assert "disk full" in writer.error
    real.close()
    for h in writer.files.values():
        h.close()


def test_telemetry_close_writes_summary(tmp_path):
    tel = Telemetry(record=True, root=tmp_path, tag="t")
    tel.bus.put(EventRecord(clock.now_ns(), "observer", "{}"))
    tel.close()
    tel.close()
    meta = json.loads((tel.session.path / "session.json").read_text(encoding="utf-8"))
    assert meta["rows"]["events"] >= 3  # session_start, the event above, session_stop
    assert meta["drops"]["frames"] == 0 and "stopped_utc" in meta


def test_nothing_written_without_record(tmp_path):
    tel = Telemetry(record=False, root=tmp_path / "s")
    tel.close()
    assert not (tmp_path / "s").exists()


def test_parse_source():
    assert parse_source("0") == 0 and parse_source(2) == 2
    assert str(parse_source("clips/a.mp4")).replace("\\", "/") == "clips/a.mp4"


def _write_clip(path, frames=12, fps=30):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (64, 48))
    for i in range(frames):
        writer.write(np.full((48, 64, 3), i * 10, np.uint8))
    writer.release()


def test_file_source_ends_cleanly_and_loops(tmp_path):
    clip = tmp_path / "clip.avi"
    _write_clip(clip)
    src = FrameSource(str(clip))
    n = 0
    while True:
        ok, _ = src.read()
        if not ok:
            break
        n += 1
    assert n == 12 and src.finished
    src.release()

    looped = FrameSource(str(clip), loop=True)
    for _ in range(30):
        assert looped.read()[0]
    assert looped.loops == 2 and not looped.finished
    looped.release()


def test_file_source_realtime_paces_frames(tmp_path):
    import time

    clip = tmp_path / "clip.avi"
    _write_clip(clip, frames=9, fps=30)
    src = FrameSource(str(clip), realtime=True)
    t0 = time.perf_counter()
    while src.read()[0]:
        pass
    assert time.perf_counter() - t0 >= 8 / 30 * 0.9
    assert src.describe()["kind"] == "file"


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        FrameSource(str(tmp_path / "nope.mp4"))

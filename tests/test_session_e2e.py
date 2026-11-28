"""Gate 1 (iv): a --dry-run --record session over FakeCapture produces every file with monotonic
timestamps. Without a real operator clip this is the end-to-end check that runs in CI."""
import csv
import json
import sys

import pytest

import fakes
import sim_bridge
from telemetry.records import RECORD_TYPES

FRAMES = 120


def _run(monkeypatch, argv):
    keys = iter([-1] * (FRAMES - 1) + [ord("q")])
    monkeypatch.setattr(sim_bridge.cv2, "VideoCapture", lambda *a, **k: fakes.FakeCapture(frames=FRAMES))
    monkeypatch.setattr(sim_bridge.cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(sim_bridge.cv2, "waitKey", lambda *_a: next(keys))
    monkeypatch.setattr(sim_bridge.cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(sim_bridge.cv2, "namedWindow", lambda *a, **k: None)
    monkeypatch.setattr(sim_bridge.mp_holistic, "Holistic", fakes.FakeHolistic)
    monkeypatch.setattr(sys, "argv", ["sim_bridge.py", *argv])
    sim_bridge.run(sim_bridge.parse_args())


def _rows(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def test_dry_run_record_session(monkeypatch, tmp_path):
    _run(monkeypatch, ["--dry-run", "--dual-hand", "--record", "--sessions-dir", str(tmp_path),
                       "--tag", "e2e", "--operator", "op-01"])
    (session,) = list(tmp_path.iterdir())
    assert session.name.endswith("_e2e")
    for record_type in RECORD_TYPES:
        assert (session / f"{record_type.STREAM}.csv").exists()
    meta = json.loads((session / "session.json").read_text(encoding="utf-8"))
    assert meta["consent"] is False and meta["operator"] == "op-01" and meta["mode"] == "dry-run"
    assert meta["rows"]["frames"] == FRAMES and meta["drops"]["frames"] == 0

    frames = _rows(session / "frames.csv")
    assert [int(r["frame_idx"]) for r in frames] == list(range(FRAMES))
    stages = ["t_grab_start_ns", "t_grab_end_ns", "t_pose_end_ns", "t_map_end_ns",
              "t_goal_set_ns", "t_render_end_ns"]
    previous_end = 0
    for row in frames:
        stamps = [int(row[s]) for s in stages]
        assert stamps == sorted(stamps), row["frame_idx"]
        assert stamps[0] >= previous_end
        previous_end = stamps[-1]
    lost = [r for r in frames if r["tracking"] == "0"]
    assert lost and all(r["commanded_x"] for r in frames)
    assert any(r["gesture"] == "index" for r in frames)
    assert any(r["clutch"] == "1" for r in frames)

    events = _rows(session / "events.csv")
    kinds = [e["kind"] for e in events]
    assert kinds[0] == "session_start" and kinds[-1] == "session_stop"
    assert "tracking_lost" in kinds and "tracking_regained" in kinds
    stamps = [int(e["t_ns"]) for e in events if e["kind"] not in ("drops",)]
    assert stamps == sorted(stamps)


def test_no_camera_images_are_written(monkeypatch, tmp_path):
    """Corte A records no camera frames at all (video, with consent, is Corte B)."""
    _run(monkeypatch, ["--dry-run", "--record", "--sessions-dir", str(tmp_path)])
    (session,) = list(tmp_path.iterdir())
    assert sorted(p.suffix for p in session.iterdir()) == [".csv"] * 5 + [".json"]


def test_default_sessions_dir_is_in_the_repository():
    import sim_bridge as sb

    args = sb.parse_args([])
    assert args.sessions_dir == str(sb.Path(sb.__file__).resolve().parents[1] / "sessions")


def test_writer_closes_when_run_raises(monkeypatch, tmp_path):
    class Boom(fakes.FakeHolistic):
        def process(self, image):
            if self.frame == 10:
                raise RuntimeError("tracker died")
            return super().process(image)

    monkeypatch.setattr(sim_bridge.mp_holistic, "Holistic", Boom)
    monkeypatch.setattr(sim_bridge.cv2, "VideoCapture", lambda *a, **k: fakes.FakeCapture(frames=FRAMES))
    monkeypatch.setattr(sim_bridge.cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(sim_bridge.cv2, "waitKey", lambda *_a: -1)
    monkeypatch.setattr(sim_bridge.cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(sys, "argv", ["sim_bridge.py", "--dry-run", "--record", "--sessions-dir", str(tmp_path)])
    with pytest.raises(RuntimeError, match="tracker died"):
        sim_bridge.run(sim_bridge.parse_args())
    (session,) = list(tmp_path.iterdir())
    meta = json.loads((session / "session.json").read_text(encoding="utf-8"))
    assert meta["rows"]["frames"] == 10 and "stopped_utc" in meta
    assert _rows(session / "events.csv")[-1]["kind"] == "session_stop"

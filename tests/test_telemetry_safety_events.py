"""The CV4HAL-00 safety layer as telemetry sees it: halted / reenable events, and telemetry that
fails while the servo thread runs (review M1, L3)."""
import csv
import json

import numpy as np

from fakes import FakeArm
from telemetry.session import Telemetry
from test_robot_link import make_link, run_ticks, servo_poses
from test_safety import E, Y, keys


def linked(monkeypatch, tmp_path, arm):
    link, clock = make_link(monkeypatch, arm)
    tel = Telemetry(record=True, root=tmp_path, tag="safety")
    link.telemetry = tel
    return link, clock, tel


def events(tel):
    with open(tel.session.path / "events.csv", newline="", encoding="utf-8") as fh:
        return [(r["kind"], json.loads(r["detail_json"])) for r in csv.DictReader(fh)]


def of(kind, rows):
    return [d for k, d in rows if k == kind]


def test_a_successful_reenable_is_logged_with_the_resync_pose(monkeypatch, tmp_path):
    pose = [262.0, 18.0, 191.0, 179.0, 3.0, -4.0]
    arm = FakeArm(errors={5: (1, 31)}, pose=pose)
    link, clock, tel = linked(monkeypatch, tmp_path, arm)
    run_ticks(link, clock, 80, keys(link, {30: E, 33: Y}, 80))
    tel.close()
    rows = events(tel)
    (halted,) = of("halted", rows)
    (reenable,) = of("reenable", rows)
    assert halted == {"halt_id": 1, "ret_code": 1, "error_code": 31}
    assert reenable["ok"] is True and reenable["halt_id"] == 1
    assert reenable["resync_xyz"] == pose[:3]
    assert len(reenable["resync_orientation_offset"]) == 3
    statuses = [d["value"] for d in of("state_change", rows)]
    assert statuses.index("HALTED - re-enabling...") < statuses.index("SERVO", 1)
    assert [k for k, _ in rows][-1] == "session_stop"


def test_a_failed_reenable_is_logged(monkeypatch, tmp_path):
    arm = FakeArm(errors={3: (1, 31)}, sticky_error=True)
    link, clock, tel = linked(monkeypatch, tmp_path, arm)
    run_ticks(link, clock, 80, keys(link, {30: E, 33: Y}, 80))
    tel.close()
    (reenable,) = of("reenable", events(tel))
    assert reenable["ok"] is False and reenable["reason"] == "not ready"
    assert reenable["error_code"] == 31 and reenable["halt_id"] == 1


def test_an_abandoned_reenable_is_logged(monkeypatch, tmp_path):
    arm = FakeArm(errors={3: (1, 31)})
    link, clock, tel = linked(monkeypatch, tmp_path, arm)
    arm.on_call = lambda name: link.stop_event.set() if name == "clean_error" else None
    run_ticks(link, clock, 80, keys(link, {30: E, 33: Y}, 80))
    tel.close()
    (reenable,) = of("reenable", events(tel))
    assert reenable["ok"] is False and reenable["reason"] == "abandoned"


def test_a_failing_telemetry_hook_never_stops_or_changes_the_servo_loop(monkeypatch, tmp_path, capsys):
    plain_arm = FakeArm()
    plain, plain_clock = make_link(monkeypatch, plain_arm)
    plain.set_goal([320.0, 40.0, 230.0])
    run_ticks(plain, plain_clock, 40)

    arm = FakeArm()
    link, clock, tel = linked(monkeypatch, tmp_path, arm)
    link.set_goal([320.0, 40.0, 230.0])

    def broken(record):
        raise RuntimeError("disk on fire")

    tel.bus.put = broken
    run_ticks(link, clock, 40)
    assert link.status == "SERVO" and not link.halted
    np.testing.assert_allclose(servo_poses(arm), servo_poses(plain_arm))
    assert link.telemetry is None, "telemetry is switched off for the link after a failure"
    assert "hook failed" in capsys.readouterr().out
    del tel.bus.put
    tel.close()

"""Characterization test: pins down what the demo path sends to the robot and shows on screen.

Written against sim_bridge.py as it is on BASE (main with the CV4HAL-00 safety fixes) and
committed before any telemetry code. It must keep passing, byte for byte on the commands, for
every later change: telemetry is an observer and the v1 window is frozen until after Expo
Ingenierias (1 Dec 2026).

Regenerate the golden file only on purpose:  CV4HAL_REGEN_GOLDEN=1 pytest tests/test_characterization.py
"""
import hashlib
import json
import os
import sys
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

import fakes
import sim_bridge

GOLDEN = Path(__file__).parent / "fixtures" / "golden_commands.json"
FRAMES = 120
REGEN = os.environ.get("CV4HAL_REGEN_GOLDEN") == "1"
SCENARIOS = {
    "single": [],
    "dual": ["--dual-hand"],
    "dual_swap": ["--dual-hand", "--swap-hands"],
}


def _round(value):
    if isinstance(value, list):
        return [_round(v) for v in value]
    if isinstance(value, float):
        return round(value, 6)
    return value


def run_bridge(monkeypatch, flags, extra_flags=()):
    """Run sim_bridge.run() over the scripted scenario and return (robot calls, frame digests)."""
    fakes.FakeRobotLink.instances.clear()
    digests = []
    keys = iter([-1] * (FRAMES - 1) + [ord("q")])

    def imshow(_name, image):
        digests.append(hashlib.sha1(np.ascontiguousarray(image).tobytes()).hexdigest()[:16])

    monkeypatch.setattr(sim_bridge, "time", fakes.FakeClock())
    monkeypatch.setattr(sim_bridge, "RobotLink", fakes.FakeRobotLink)
    monkeypatch.setattr(sim_bridge.cv2, "VideoCapture", lambda *a, **k: fakes.FakeCapture(frames=FRAMES))
    monkeypatch.setattr(sim_bridge.cv2, "imshow", imshow)
    monkeypatch.setattr(sim_bridge.cv2, "waitKey", lambda *_a: next(keys))
    monkeypatch.setattr(sim_bridge.cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(sim_bridge.cv2, "namedWindow", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(sim_bridge.mp_holistic, "Holistic", fakes.FakeHolistic)
    monkeypatch.setattr(sys, "argv", ["sim_bridge.py", *flags, *extra_flags])

    sim_bridge.run(sim_bridge.parse_args())
    (robot,) = fakes.FakeRobotLink.instances
    return [_round(list(c)) for c in robot.calls], digests


def run_servo(monkeypatch, telemetry=None):
    """Drive RobotLink against FakeArm: connect sequence, a goal schedule over 40 servo ticks with
    two failing commands (12 and 13: the link must HALT and stay halted), gripper changes, then
    shutdown. Returns the FakeArm call log."""
    clock = fakes.SimClock()
    monkeypatch.setattr(sim_bridge, "time", clock)
    arm_box = {}

    def make_arm(ip, *a, **k):
        arm_box["arm"] = fakes.FakeArm(errors={12: (1, 31), 13: (1, 31)})
        return arm_box["arm"]

    import xarm.wrapper

    monkeypatch.setattr(xarm.wrapper, "XArmAPI", make_arm)
    started = []
    monkeypatch.setattr(threading.Thread, "start", lambda self: started.append(self))

    if telemetry is not None:
        monkeypatch.setattr(sim_bridge.RobotLink, "_attach_observer", lambda self: None)
        link = sim_bridge.RobotLink("127.0.0.1", 30, telemetry=telemetry)
    else:
        link = sim_bridge.RobotLink("127.0.0.1", 30)
    link.connect()
    assert len(started) == 1 and started[0]._target == link.servo_loop
    arm = arm_box["arm"]

    goals = {0: ([300.0, 40.0, 250.0], [10.0, -5.0, 20.0]),
             10: ([200.0, -60.0, 150.0], None),
             25: ([260.0, 0.0, 210.0], [0.0, 0.0, -30.0])}

    def on_tick(tick):
        if tick + 1 in goals:
            link.set_goal(*goals[tick + 1])
        if tick == 6:
            link.set_gripper(True)
        if tick == 20:
            link.set_gripper(False)
        if tick >= 39:
            link.stop_event.set()

    link.set_goal(*goals[0])
    clock.on_tick = on_tick
    link.servo_loop()
    link.thread = None
    link.shutdown()
    return [[name, _round([_plain(a) for a in args]), {k: _round(_plain(v)) for k, v in sorted(kwargs.items())}]
            for name, args, kwargs in arm.calls]


def _plain(value):
    if isinstance(value, np.ndarray):
        return [float(v) for v in value]
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.floating):
        return float(value)
    return value


def _platform_key():
    return f"cv2-{cv2.__version__}"


def _load_golden():
    if not GOLDEN.exists():
        return {}
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


def _save_golden(data):
    GOLDEN.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def _assert_close(actual, expected, path="root"):
    assert type(actual) is type(expected) or (
        isinstance(actual, (int, float)) and isinstance(expected, (int, float))), path
    if isinstance(expected, list):
        assert len(actual) == len(expected), f"{path}: length {len(actual)} != {len(expected)}"
        for i, (a, e) in enumerate(zip(actual, expected)):
            _assert_close(a, e, f"{path}[{i}]")
    elif isinstance(expected, dict):
        assert sorted(actual) == sorted(expected), path
        for k in expected:
            _assert_close(actual[k], expected[k], f"{path}.{k}")
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, abs=1e-5), path
    else:
        assert actual == expected, path


TELEMETRY_MODES = {
    "off": lambda tmp: [],
    "record": lambda tmp: ["--record", "--sessions-dir", str(tmp), "--tag", "golden"],
}


@pytest.mark.parametrize("mode", sorted(TELEMETRY_MODES))
@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_bridge_commands_match_golden(monkeypatch, tmp_path, name, mode):
    if REGEN and mode != "off":
        pytest.skip("golden is generated with telemetry off")
    calls, digests = run_bridge(monkeypatch, SCENARIOS[name], TELEMETRY_MODES[mode](tmp_path))
    if mode == "record":
        (session,) = list(tmp_path.iterdir())
        frames = (session / "frames.csv").read_text(encoding="utf-8").splitlines()
        assert len(frames) == FRAMES + 1, "one row per frame plus the header"
    assert len(digests) == FRAMES
    golden = _load_golden()
    if REGEN:
        golden.setdefault("bridge", {})[name] = calls
        golden.setdefault("frames", {}).setdefault(_platform_key(), {})[name] = digests
        _save_golden(golden)
        return
    _assert_close(calls, golden["bridge"][name])
    recorded = golden.get("frames", {}).get(_platform_key())
    if recorded is not None and name in recorded:
        assert digests == recorded[name], "v1 window pixels changed"


@pytest.mark.parametrize("mode", ["off", "record"])
def test_servo_link_matches_golden(monkeypatch, tmp_path, mode):
    tel = None
    if mode == "record":
        from telemetry.session import Telemetry

        tel = Telemetry(record=True, root=tmp_path, tag="servo")
    calls = run_servo(monkeypatch, tel)
    if tel is not None:
        tel.close()
        ticks = (tel.session.path / "servo.csv").read_text(encoding="utf-8").splitlines()
        assert len(ticks) == 13 + 1, "one row per servo command sent (13 before the halt)"
        events = (tel.session.path / "events.csv").read_text(encoding="utf-8")
        assert "halted" in events and "gripper_cmd" in events
        if REGEN:
            return
    golden = _load_golden()
    if REGEN:
        golden["servo"] = calls
        _save_golden(golden)
        return
    _assert_close(calls, golden["servo"])


def test_scenario_exercises_every_branch(monkeypatch):
    """Guard against a scenario that silently stops covering a feature."""
    calls, _ = run_bridge(monkeypatch, ["--dual-hand"])
    grips = [c[1] for c in calls if c[0] == "set_gripper"]
    goals = [c for c in calls if c[0] == "set_goal"]
    assert True in grips and False in grips
    orientations = {tuple(c[2]) for c in goals}
    assert len(orientations) > 5
    zs = [c[1][2] for c in goals[50:60]]
    xs = [c[1][0] for c in goals[50:60]]
    assert len(set(xs)) == 1 and len(set(zs)) > 1, "middle pinch should lock X/Y and move Z"

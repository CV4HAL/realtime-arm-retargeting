"""RobotLink behaviour, driven against FakeArm with a simulated clock (no robot, no threads)."""
import numpy as np
import pytest

import sim_bridge
from fakes import FakeArm, SimClock

BASE_ORIENTATION = [180.0, 0.0, 0.0]


def make_link(monkeypatch, arm):
    clock = SimClock()
    monkeypatch.setattr(sim_bridge, "time", clock)
    link = sim_bridge.RobotLink("127.0.0.1", 30)
    link.arm = arm
    link.orientation = list(BASE_ORIENTATION)
    link.status = "SERVO"
    return link, clock


def run_ticks(link, clock, ticks, schedule=None):
    """Run servo_loop in this thread for `ticks` iterations; `schedule[i]` runs after iteration i."""
    schedule = schedule or {}

    def on_tick(i):
        if i in schedule:
            schedule[i]()
        if i + 1 >= ticks:
            link.stop_event.set()

    clock.on_tick = on_tick
    link.servo_loop()


def expected_commands(goals, ticks, start=None, orient_goal=(0.0, 0.0, 0.0)):
    """What limit_step + wrap_angle should produce, tick by tick, for a goal schedule."""
    command = np.array(start if start is not None else sim_bridge.BOX_CENTER_MM, dtype=float)
    orient = np.zeros(3)
    goal = np.array(goals[0], dtype=float)
    out = []
    for i in range(ticks):
        if i in goals:
            goal = np.array(goals[i], dtype=float)
        command = sim_bridge.limit_step(command, goal)
        orient = sim_bridge.limit_step(orient, np.asarray(orient_goal, dtype=float), sim_bridge.MAX_ANGLE_STEP_DEG)
        angles = sim_bridge.wrap_angle(np.asarray(BASE_ORIENTATION) + orient)
        out.append([*command, *angles])
    return out


def servo_poses(arm):
    return [c[1][0] for c in arm.calls if c[0] == "set_servo_cartesian"]


def test_normal_ticks_follow_limit_step_and_wrap_angle(monkeypatch):
    arm = FakeArm()
    link, clock = make_link(monkeypatch, arm)
    goals = {0: [330.0, 60.0, 150.0], 20: [200.0, -100.0, 260.0]}
    link.set_goal(goals[0], [10.0, -5.0, 25.0])
    run_ticks(link, clock, 40, {19: lambda: link.set_goal(goals[20], [10.0, -5.0, 25.0])})
    poses = servo_poses(arm)
    assert len(poses) == 40
    expected = expected_commands(goals, 40, orient_goal=(10.0, -5.0, 25.0))
    np.testing.assert_allclose(poses, expected, atol=1e-9)
    assert all(c[2] == {"is_radian": False} for c in arm.calls if c[0] == "set_servo_cartesian")
    steps = np.linalg.norm(np.diff(np.asarray(poses)[:, :3], axis=0), axis=1)
    assert steps.max() <= sim_bridge.MAX_STEP_MM + 1e-9
    assert "motion_enable" not in arm.names()


def test_set_gripper_only_sends_on_change(monkeypatch):
    arm = FakeArm()
    link, _ = make_link(monkeypatch, arm)
    for closed in (False, True, True, True, False, False, True):
        link.set_gripper(closed)
    assert arm.calls == [("close_lite6_gripper", (), {"sync": False}),
                         ("open_lite6_gripper", (), {"sync": False}),
                         ("close_lite6_gripper", (), {"sync": False})]


def test_without_arm_set_gripper_only_tracks_state(monkeypatch):
    link, _ = make_link(monkeypatch, None)
    link.set_gripper(True)
    assert link.gripper_closed is True


@pytest.mark.xfail(strict=True, reason="Bug 2 (docs/SIM_TO_REAL.md): fixed by CV4HAL-00, "
                   "an error now leaves the link HALTED until the operator presses E")
def test_bug2_error_triggers_automatic_reenable_within_2_1_s(monkeypatch):
    """Documents Bug 2 on main: after an error the loop re-enables motion by itself."""
    arm = FakeArm(errors={5: (1, 31)})
    link, clock = make_link(monkeypatch, arm)
    link.set_goal([300.0, 0.0, 200.0])
    first_error_t = {}

    def mark():
        first_error_t.setdefault("t", clock.now)

    run_ticks(link, clock, 90, {5: mark})
    names = arm.names()
    assert "motion_enable" in names, "on main, an error is followed by an automatic recover()"
    i = names.index("motion_enable")
    # every loop iteration is one 1/30 s tick; recover() runs in the same iteration as the error
    ticks_before = sum(1 for n in names[:i] if n == "set_servo_cartesian")
    assert (ticks_before - 6) / 30.0 < 2.1


def test_shutdown_stops_the_arm_and_disconnects(monkeypatch):
    arm = FakeArm()
    link, _ = make_link(monkeypatch, arm)
    link.shutdown()
    # CV4HAL-00 changed this sequence on purpose (Bug 1): the tool is now turned off around the
    # stop. What must not change: the arm is stopped (4), put in position mode and disconnected.
    names = [n for n in arm.names() if n not in ("stop_lite6_gripper", "get_tgpio_output_digital")]
    assert names == ["set_state", "set_mode", "set_state", "disconnect"]
    assert [c[1] for c in arm.calls if c[0] in ("set_state", "set_mode")] == [(4,), (0,), (0,)]
    assert link.status == "DISCONNECTED"

"""SimArm: the XArmAPI surface the bridge uses, on MuJoCo (manual stepping)."""
import socket

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from simulation.sim_arm import SimArm  # noqa: E402

SURFACE = ("connected", "error_code", "warn_code", "state", "mode", "clean_error", "clean_warn",
           "motion_enable", "set_mode", "set_state", "move_gohome", "get_position", "set_position",
           "set_servo_cartesian", "get_err_warn_code", "open_lite6_gripper", "close_lite6_gripper",
           "stop_lite6_gripper", "get_tgpio_output_digital", "disconnect",
           "register_report_callback", "release_report_callback", "emergency_stop")
DOWN = [180.0, 0.0, 0.0]


def ready(tool="suction"):
    arm = SimArm(tool=tool)
    arm.clean_error()
    arm.clean_warn()
    arm.motion_enable(enable=True)
    arm.set_mode(0)
    arm.set_state(0)
    assert arm.move_gohome(speed=30, wait=True) == 0
    return arm


def servo_to(arm, target, seconds=1.0, rate=30):
    for _ in range(int(seconds * rate)):
        arm.set_servo_cartesian([*target, *DOWN], is_radian=False)
        arm.step(arm.physics_hz // rate)


def test_bridge_surface_exists():
    from fakes import FakeArm

    arm, fake = SimArm(), FakeArm()
    for name in SURFACE:
        assert hasattr(arm, name), name
    for call in (lambda a: a.get_position(), lambda a: a.get_err_warn_code()):
        ours, theirs = call(arm), call(fake)
        assert type(ours) is type(theirs) and len(ours) == len(theirs)
        assert isinstance(ours[0], int) and len(ours[1]) == len(theirs[1])
    code, outputs = arm.get_tgpio_output_digital()  # the SDK returns 5 tool outputs (FakeArm: 2)
    assert code == 0 and len(outputs) == 5
    for call in (lambda a: a.clean_error(), lambda a: a.set_mode(0), lambda a: a.set_state(0),
                 lambda a: a.motion_enable(enable=True), lambda a: a.open_lite6_gripper(sync=False)):
        assert call(arm) == 0
    assert arm.is_simulation_robot is True and arm.default_is_radian is False


def test_servo_cartesian_follows_a_target():
    arm = ready()
    _, start = arm.get_position()
    target = np.array(start[:3]) + [20.0, 0.0, 0.0]
    servo_to(arm, target)
    _, pose = arm.get_position()
    assert np.linalg.norm(np.array(pose[:3]) - target) < 0.5
    assert abs(abs(pose[3]) - 180.0) < 0.5 and abs(pose[4]) < 0.5, "degrees, tool pointing down"


def test_set_position_waits_until_arrived():
    arm = ready()
    assert arm.set_position(250.0, 0.0, 200.0, *DOWN, speed=100, wait=True) == 0
    _, pose = arm.get_position()
    assert np.linalg.norm(np.array(pose[:3]) - [250.0, 0.0, 200.0]) < 0.5


def test_unreachable_servo_target_stays_finite():
    arm = ready()
    servo_to(arm, [900.0, 0.0, 200.0], seconds=1.0)
    code, pose = arm.get_position()
    assert code == 0 and np.all(np.isfinite(pose))
    assert arm.error_code == 0


def test_commands_are_ignored_when_stopped():
    arm = ready()
    _, before = arm.get_position()
    assert arm.set_state(4) == 0 and arm.state == 4
    assert arm.set_servo_cartesian([before[0] + 30, *before[1:3], *DOWN]) != 0
    arm.step(250)
    _, after = arm.get_position()
    assert np.linalg.norm(np.array(after[:3]) - before[:3]) < 0.5


def test_tool_outputs_follow_the_sdk_mapping():
    arm = SimArm()
    arm.open_lite6_gripper()
    assert arm.get_tgpio_output_digital()[1][:2] == [1, 0]
    arm.close_lite6_gripper()
    assert arm.get_tgpio_output_digital()[1][:2] == [0, 1]
    arm.stop_lite6_gripper()
    assert arm.get_tgpio_output_digital()[1][:2] == [0, 0]


def test_suction_picks_and_drops_the_part():
    arm = ready("suction")
    part, _ = arm.part_pose()
    above = part + [0.0, 0.0, 15.0 + 40.0]
    assert arm.set_position(*above, *DOWN, speed=100, wait=True) == 0
    servo_to(arm, part + [0.0, 0.0, 15.0], seconds=1.5)   # cup on the top face
    arm.close_lite6_gripper()                             # suction on
    arm.step(100)
    servo_to(arm, part + [0.0, 0.0, 15.0 + 50.0], seconds=2.0)
    lifted, _ = arm.part_pose()
    assert lifted[2] - part[2] >= 45.0, lifted - part
    arm.stop_lite6_gripper()                              # suction off
    arm.step(500)
    dropped, _ = arm.part_pose()
    assert dropped[2] < lifted[2] - 30.0


def test_part_in_bin():
    arm = SimArm()
    assert arm.part_in_bin() is False
    arm.place_part(arm.bin_centre_mm() + [0.0, 0.0, 25.0])
    arm.step(500)
    assert arm.part_in_bin() is True


def test_reports_reach_the_observer():
    from telemetry.bus import TelemetryBus
    from telemetry.robot_observer import RobotObserver

    arm = ready()
    bus = TelemetryBus(record=False)
    observer = RobotObserver(bus, "sim", "sdk_callback", arm=arm).start()
    try:
        arm.step(arm.physics_hz)  # 1 s simulated
    finally:
        observer.stop()
    fast = bus.recent("robot_fast")
    assert len(fast) >= 25 and all(np.all(np.isfinite(r.joints)) for r in fast)
    assert bus.recent("robot_rich")[-1].is_simulation is True


def test_simarm_opens_no_socket(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("SimArm must not open sockets")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    test_suction_picks_and_drops_the_part()


def test_the_arm_stays_where_a_move_ended():
    arm = ready()
    arm.set_position(250.0, 0.0, 200.0, *DOWN, speed=100, wait=False)
    arm.step(arm.physics_hz * 4)  # the move takes ~2 s; then 2 s of holding
    _, pose = arm.get_position()
    assert np.linalg.norm(np.array(pose[:3]) - [250.0, 0.0, 200.0]) < 0.5

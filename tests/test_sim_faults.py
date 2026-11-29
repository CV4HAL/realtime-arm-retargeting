"""SimArm faults: collision stop (C31) and recovery, joint limit (C23), unstable physics (C29),
and the real RobotLink safety layer reacting to them."""
import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

import sim_bridge  # noqa: E402
from simulation.sim_arm import SimArm  # noqa: E402
from test_robot_link import make_link, run_ticks  # noqa: E402
from test_safety import E, Y  # noqa: E402

DOWN = [180.0, 0.0, 0.0]
STEPS_PER_TICK = 16  # 500 Hz physics, 30 Hz servo loop


def ready(tool="suction"):
    arm = SimArm(tool=tool)
    for call in (arm.clean_error, arm.clean_warn, lambda: arm.motion_enable(enable=True),
                 lambda: arm.set_mode(1), lambda: arm.set_state(0)):
        assert call() == 0
    return arm


def push_down(arm, seconds=1.5, depth_mm=60.0):
    """Servo the TCP below the platform top (z 90 mm), clear of the part and the bin."""
    target = [320.0, -120.0, 90.0 - depth_mm]
    for _ in range(int(seconds * 30)):
        arm.set_servo_cartesian([*target, *DOWN])
        arm.step(STEPS_PER_TICK)
        if arm.error_code:
            break


def test_pushing_into_the_platform_raises_c31_and_holds_the_measured_pose():
    arm = ready()
    push_down(arm)
    assert arm.error_code == 31 and arm.state == 4
    held = np.array(arm.fault_hold_qpos)
    arm.step(arm.physics_hz // 2)
    assert arm.robot_contact_force() < 0.2 * arm.collision_threshold_n
    assert np.max(np.abs(np.degrees(arm._arm_q() - held))) < 1.0, "it stays where it stopped"
    assert arm.set_servo_cartesian([250.0, 0.0, 200.0, *DOWN]) != 0


def test_clean_error_fails_while_the_contact_persists_then_succeeds(monkeypatch):
    arm = ready()
    push_down(arm)
    assert arm.error_code == 31
    monkeypatch.setattr(arm, "robot_contact_force", lambda: 50.0)
    arm.step(50)
    arm.clean_error()
    assert arm.error_code == 31
    monkeypatch.setattr(arm, "robot_contact_force", lambda: 0.0)
    arm.step(int(0.1 * arm.physics_hz))
    arm.clean_error()
    assert arm.error_code == 31, "quiet for only 0.1 s"
    arm.step(int(0.15 * arm.physics_hz))
    arm.clean_error()
    assert arm.error_code == 0


def test_robotlink_halts_and_reenables_with_e_then_y_on_simarm(monkeypatch):
    arm = ready()
    link, clock = make_link(monkeypatch, arm)
    _, pose = arm.get_position()
    link.orientation = list(pose[3:6])
    link.command = np.asarray(pose[:3], float)
    link.set_goal([320.0, -120.0, 30.0])        # through the platform
    sent = []
    real_send = arm.set_servo_cartesian

    seen = {}

    def spy(mvpose, **kw):
        if "halt" in seen and not link.halted and "first" not in seen:
            seen["pose"] = np.asarray(arm.get_position()[1][:3])  # where the arm is, before it
            seen["first"] = np.asarray(mvpose[:3], float)
        sent.append(np.asarray(mvpose[:3], float))
        return real_send(mvpose, **kw)

    arm.set_servo_cartesian = spy

    def tick(i):
        arm.step(STEPS_PER_TICK)
        if link.halted and "halt" not in seen:
            seen["halt"] = i
            link.set_goal([300.0, -60.0, 220.0])  # the operator moves away from the platform
        h = seen.get("halt")
        link.request_reenable({h + 30: E, h + 33: Y}.get(i) if h is not None else None)

    run_ticks(link, clock, 400, {i: (lambda i=i: tick(i)) for i in range(400)})
    assert "halt" in seen and arm.error_code == 0, "the collision halted the link, then cleared"
    assert "first" in seen and not link.halted, link.status
    assert np.linalg.norm(seen["first"] - seen["pose"]) <= sim_bridge.MAX_STEP_MM + 0.5


def drive_joint(arm, index, target_rad, ticks=90):
    with arm.lock:
        arm._hold_q = arm.data.ctrl[:6].copy()
        arm._hold_q[index] = target_rad
    for _ in range(ticks):
        arm.step(STEPS_PER_TICK)
        if arm.error_code:
            break


def test_joint_limit_raises_23():
    """Turn the base (joint 1) onto its +360 deg limit: nothing is in the way."""
    arm = ready()
    drive_joint(arm, 0, arm.model.jnt_range[arm.sm.arm_joint_ids[0], 1])
    assert arm.error_code == 23 and arm.state == 4


def test_folding_the_arm_into_itself_raises_22():
    """Straightening the elbow from home drives the forearm into the arm (seen at ~19 deg)."""
    arm = ready()
    drive_joint(arm, 2, arm.model.jnt_range[arm.sm.arm_joint_ids[2], 0])
    assert arm.error_code == 22 and arm.state == 4


def test_non_finite_physics_raises_an_error_not_nan_poses():
    arm = ready()
    _, before = arm.get_position()
    with arm.lock:
        arm.data.qvel[arm.sm.arm_dof_adr[1]] = np.nan
    arm.step(5)
    assert arm.error_code == 29 and arm.state == 4
    code, pose = arm.get_position()
    assert np.all(np.isfinite(pose))
    assert np.linalg.norm(np.array(pose[:3]) - before[:3]) < 1.0


# ---- final review fixes ---------------------------------------------------------------------

def _fault_during_the_readiness_check(arm, fault):
    """Make a fault land right after the command's readiness check, from another thread (like
    the physics thread latching C31, or the UI thread's X)."""
    import threading

    original = arm._ready_for_motion
    holder = {}

    def racy():
        code = original()
        def other():
            with arm.lock:
                fault()
        t = threading.Thread(target=other)
        t.start()
        t.join(0.2)  # with the check under the lock, the fault waits for the command to finish
        holder["thread"] = t
        return code

    arm._ready_for_motion = racy
    return holder


@pytest.mark.parametrize("command", ["servo", "position"])
@pytest.mark.parametrize("which", ["c31", "x"])
def test_a_fault_is_never_undone_by_a_command_in_flight(command, which):
    arm = ready()
    fault = (lambda: arm._fault(31)) if which == "c31" else (lambda: arm.set_state(4))
    holder = _fault_during_the_readiness_check(arm, fault)
    if command == "servo":
        arm.set_servo_cartesian([250.0, 0.0, 120.0, *DOWN])
    else:
        arm.set_position(250.0, 0.0, 120.0, *DOWN, speed=100, wait=False)
    holder["thread"].join(2.0)
    _, before = arm.get_position()
    arm.step(arm.physics_hz // 2)
    _, after = arm.get_position()
    assert arm.state == 4, "the stop wins"
    assert np.linalg.norm(np.array(after[:3]) - before[:3]) < 6.0, "and the arm does not keep moving"


def test_unstable_physics_is_caught_every_time_and_time_never_goes_back():
    arm = ready()
    times = []
    for blow_up in range(2):
        arm.step(100)
        t_before = arm.sim_time_s
        with arm.lock:
            arm.data.qvel[arm.sm.arm_dof_adr[1]] = np.nan
        arm.step(5)
        assert arm.error_code == 29 and arm.state == 4, f"blow-up {blow_up + 1}"
        assert arm.sim_time_s >= t_before, "simulated time never jumps back"
        _, pose = arm.get_position()
        assert np.all(np.isfinite(pose)) and pose[2] > 150.0, "the arm stays where it was"
        times.append(arm.sim_time_s)
        assert arm.clean_error() == 0 and arm.set_state(0) == 0   # E then Y
    assert times[1] > times[0]


def test_a_dying_physics_thread_latches_an_error_instead_of_hanging():
    import time

    arm = SimArm(realtime=True)
    try:
        def broken():
            raise RuntimeError("physics bug")

        arm._control = broken
        deadline = time.monotonic() + 3
        while arm.error_code == 0 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert arm.error_code == 29 and arm.state == 4
        assert not arm._thread.is_alive()
        t0 = time.monotonic()
        assert arm._wait(lambda: False, timeout_s=0.5) is False
        assert time.monotonic() - t0 < 2.0, "waiting has a wall-clock limit too"
    finally:
        arm.disconnect()

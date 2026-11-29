"""--sim mujoco: the bridge drives SimArm through the unchanged RobotLink."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import sim_bridge

SRC = Path(__file__).resolve().parents[1] / "src"


def test_importing_the_bridge_does_not_import_mujoco():
    code = ("import sys; sys.path.insert(0, r'%s'); import sim_bridge; "
            "assert 'mujoco' not in sys.modules, 'mujoco imported'" % SRC)
    subprocess.run([sys.executable, "-c", code], check=True)


def test_sim_rejects_dry_run_and_ip(monkeypatch, capsys):
    import simulation

    monkeypatch.setattr(simulation, "is_available", lambda: True)  # flag parsing only; CI has no mujoco
    with pytest.raises(SystemExit):
        sim_bridge.parse_args(["--sim", "mujoco", "--dry-run"])
    with pytest.raises(SystemExit):
        sim_bridge.parse_args(["--sim", "mujoco", "--ip", "192.168.1.50"])
    args = sim_bridge.parse_args(["--sim", "mujoco"])
    assert args.observer == "sdk_callback" and args.sim_tool == "suction" and args.sim_seed == 0
    assert sim_bridge.parse_args([]).observer == "raw_socket", "--ip runs keep their default"


def test_sim_without_mujoco_says_how_to_install(monkeypatch, capsys):
    import simulation

    monkeypatch.setattr(simulation, "is_available", lambda: False)
    with pytest.raises(SystemExit):
        sim_bridge.parse_args(["--sim", "mujoco"])
    assert "requirements-sim.txt" in capsys.readouterr().err


def test_robotlink_uses_the_arm_factory():
    made = []

    class Arm:
        connected = True

    def factory():
        made.append(Arm())
        return made[-1]

    link = sim_bridge.RobotLink("mujoco", 30, arm_factory=factory)
    link.prepare = link.go_home = link.start_servo = lambda: None
    link.connect()
    assert link.arm is made[0]


mujoco_tests = pytest.mark.skipif(not __import__("simulation").is_available(), reason="needs mujoco")


@mujoco_tests
def test_sim_flag_uses_simarm_and_no_xarm(monkeypatch):
    import fakes
    import xarm.wrapper
    from simulation import sim_arm

    def no_xarm(*a, **k):
        raise AssertionError("--sim must not create an XArmAPI")

    monkeypatch.setattr(xarm.wrapper, "XArmAPI", no_xarm)
    arms = []
    real_init = sim_arm.SimArm.__init__

    def track(self, *a, **k):
        real_init(self, *a, **k)
        arms.append(self)

    monkeypatch.setattr(sim_arm.SimArm, "__init__", track)
    frames = 60
    keys = iter([-1] * (frames - 1) + [ord("q")])
    monkeypatch.setattr(sim_bridge.cv2, "VideoCapture", lambda *a, **k: fakes.FakeCapture(frames=frames))
    monkeypatch.setattr(sim_bridge.cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(sim_bridge.cv2, "waitKey", lambda *_a: next(keys))
    monkeypatch.setattr(sim_bridge.cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(sim_bridge.mp_holistic, "Holistic", fakes.FakeHolistic)
    sent = []
    real_send = sim_arm.SimArm.set_servo_cartesian
    monkeypatch.setattr(sim_arm.SimArm, "set_servo_cartesian",
                        lambda self, mvpose, **kw: (sent.append(list(mvpose)), real_send(self, mvpose, **kw))[1])
    sim_bridge.run(sim_bridge.parse_args(["--sim", "mujoco"]))
    (arm,) = arms
    assert arm.realtime is True and len(sent) > 0
    assert arm.get_tgpio_output_digital()[1][:2] == [0, 0], "tool off at exit"
    assert arm.connected is False and not arm._thread.is_alive()


@mujoco_tests
def test_realtime_mode_keeps_pace_with_the_wall_clock():
    import time

    from simulation.sim_arm import SimArm

    arm = SimArm(realtime=True)
    try:
        t0, s0 = time.perf_counter(), arm.sim_time_s
        time.sleep(1.0)
        ratio = (arm.sim_time_s - s0) / (time.perf_counter() - t0)
    finally:
        arm.disconnect()
    assert 0.8 < ratio < 1.1, ratio


@mujoco_tests
def test_shutdown_drops_a_held_part(monkeypatch):
    from test_robot_link import make_link
    from test_sim_arm import DOWN, ready, servo_to

    arm = ready("suction")
    part, _ = arm.part_pose()
    arm.set_position(*(part + [0.0, 0.0, 55.0]), *DOWN, speed=100, wait=True)
    servo_to(arm, part + [0.0, 0.0, 15.0], seconds=1.5)
    arm.close_lite6_gripper()
    arm.step(100)
    servo_to(arm, part + [0.0, 0.0, 65.0], seconds=2.0)
    held, _ = arm.part_pose()
    assert held[2] - part[2] > 40.0
    link, _ = make_link(monkeypatch, arm)
    link.shutdown()
    arm.step(arm.physics_hz)
    dropped, _ = arm.part_pose()
    assert held[2] - dropped[2] >= 20.0
    assert np.all(np.asarray(arm.get_tgpio_output_digital()[1][:2]) == 0)

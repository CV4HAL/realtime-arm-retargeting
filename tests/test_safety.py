"""CV4HAL-00 safety fixes: HALTED after an error, manual re-enable with resync, tool off at exit."""
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

import sim_bridge
from fakes import FakeArm
from test_robot_link import make_link, run_ticks, servo_poses

RECOVERY_CALLS = {"motion_enable", "clean_error", "clean_warn"}


# ---------------------------------------------------------------------------------------------
# (a) an error halts the link
# ---------------------------------------------------------------------------------------------

def test_error_halts_and_nothing_is_sent_for_10_simulated_seconds(monkeypatch):
    arm = FakeArm(errors={5: (1, 31)})
    link, clock = make_link(monkeypatch, arm)
    link.set_goal([320.0, 50.0, 220.0])
    snapshot = {}

    def take():
        snapshot["command"] = link.command.copy()
        snapshot["orient"] = link.orientation_command.copy()
        snapshot["calls"] = len(arm.calls)

    def move_goal():  # the operator keeps moving while the arm is halted
        link.set_goal([150.0, -140.0, 120.0], [25.0, 20.0, 40.0])

    ticks = 6 + 300  # 300 ticks at 30 Hz = 10 s
    run_ticks(link, clock, ticks, {5: take, 50: move_goal})
    assert link.halted
    assert link.status.startswith("HALTED 1/31") and "press E" in link.status
    after = arm.calls[snapshot["calls"]:]
    assert after == [], f"calls while halted: {[c[0] for c in after]}"
    assert not RECOVERY_CALLS & set(arm.names())
    np.testing.assert_array_equal(link.command, snapshot["command"])
    np.testing.assert_array_equal(link.orientation_command, snapshot["orient"])
    assert len(servo_poses(arm)) == 6


def test_error_code_without_a_failing_return_also_halts(monkeypatch):
    arm = FakeArm(errors={3: (0, 22)})
    link, clock = make_link(monkeypatch, arm)
    run_ticks(link, clock, 30)
    assert link.halted and link.status.startswith("HALTED 0/22")
    assert len(servo_poses(arm)) == 4


# ---------------------------------------------------------------------------------------------
# (b) manual re-enable: once, in the servo thread, without a jump
# ---------------------------------------------------------------------------------------------

def test_reenable_runs_once_and_resyncs_to_the_real_pose(monkeypatch):
    real_pose = [262.0, 18.0, 191.0, 179.0, 3.0, -4.0]
    arm = FakeArm(errors={5: (1, 31)}, pose=real_pose)
    link, clock = make_link(monkeypatch, arm)
    link.set_goal([300.0, 0.0, 200.0])
    far_goal = np.array([262.0 + 150.0, 18.0, 191.0])  # 150 mm away from where the arm is

    schedule = {
        20: lambda: link.set_goal(far_goal, [10.0, 0.0, 0.0]),
        40: link.request_reenable,
        41: link.request_reenable,  # a second press while already re-enabled does nothing
    }
    run_ticks(link, clock, 80, schedule)

    names = arm.names()
    assert names.count("motion_enable") == 1 and names.count("clean_error") == 1
    i = names.index("clean_error")
    assert names[i:i + 6] == ["clean_error", "clean_warn", "motion_enable", "set_mode", "set_state",
                              "get_position"]
    assert not link.halted and link.status == "SERVO"
    after = servo_poses(arm)[6:]
    first = np.asarray(after[0])
    assert np.linalg.norm(first[:3] - np.asarray(real_pose[:3])) <= sim_bridge.MAX_STEP_MM + 1e-9
    steps = np.linalg.norm(np.diff(np.asarray(after)[:, :3], axis=0), axis=1)
    assert steps.max() <= sim_bridge.MAX_STEP_MM + 1e-9
    # orientation resync: the first command keeps the real orientation within one 2-degree step
    angle_err = np.abs(sim_bridge.wrap_angle(first[3:] - np.asarray(real_pose[3:])))
    assert angle_err.max() <= sim_bridge.MAX_ANGLE_STEP_DEG + 1e-9


def test_no_catch_up_burst_after_a_slow_reenable(monkeypatch):
    """recover() talks to the controller and takes time. The servo loop must not then send the
    missed ticks back-to-back to catch up: each command is <= 8 mm, but a burst moves the arm
    faster than 8 mm per period (seen once in the simulator as an 8.97 mm report step)."""
    arm = FakeArm(errors={3: (1, 31)})
    link, clock = make_link(monkeypatch, arm)
    link.set_goal([400.0, 0.0, 200.0])
    original = link.recover

    def slow_recover():
        clock.now += 0.25  # ~7 periods spent talking to the controller
        return original()

    link.recover = slow_recover
    run_ticks(link, clock, 60, {10: link.request_reenable})
    resumed = clock.sleeps[12:]
    assert min(resumed) >= link.period * 0.99, f"burst after re-enable: sleeps {resumed[:8]}"


def test_reenable_happens_in_the_servo_thread(monkeypatch):
    arm = FakeArm(errors={2: (1, 31)})
    link, clock = make_link(monkeypatch, arm)
    threads = {}
    original = link.recover

    def spy():
        threads["recover"] = threading.current_thread().name
        return original()

    link.recover = spy
    servo = threading.Thread(target=lambda: run_ticks(link, clock, 40), name="servo-under-test")
    clock.on_tick = None
    caller = {}

    def press():
        caller["thread"] = threading.current_thread().name
        link.request_reenable()

    # press from the main thread once the servo thread has halted
    servo.start()
    deadline = 200
    while not link.halted and deadline:
        deadline -= 1
        servo.join(timeout=0.005)
    press()
    servo.join(timeout=5)
    assert caller["thread"] == threading.main_thread().name
    assert threads.get("recover") in (None, "servo-under-test")


def test_request_reenable_only_sets_a_flag():
    link = sim_bridge.RobotLink("127.0.0.1", 30)
    link.arm = FakeArm()
    link.request_reenable()
    assert link.reenable_event.is_set() and link.arm.calls == []


def test_reenable_request_while_running_normally_changes_nothing(monkeypatch):
    arm = FakeArm()
    link, clock = make_link(monkeypatch, arm)
    link.set_goal([300.0, 0.0, 200.0])
    run_ticks(link, clock, 20, {5: link.request_reenable})
    assert not RECOVERY_CALLS & set(arm.names())
    assert len(servo_poses(arm)) == 20


# ---------------------------------------------------------------------------------------------
# (c) a failed re-enable stays halted and never retries on its own
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("fail", [{"motion_enable": 1}, {"clean_error": 9}, {"get_position": 2}])
def test_failed_reenable_stays_halted_without_retry(monkeypatch, fail):
    arm = FakeArm(errors={3: (1, 1)}, fail=fail)
    link, clock = make_link(monkeypatch, arm)
    run_ticks(link, clock, 200, {10: link.request_reenable})
    assert link.halted and "re-enable failed" in link.status
    assert arm.names().count("clean_error") == 1, "exactly one attempt, no automatic retry"
    assert len(servo_poses(arm)) == 4


def test_second_press_after_a_failure_can_succeed(monkeypatch):
    arm = FakeArm(errors={3: (1, 1)}, fail={"motion_enable": 1})
    link, clock = make_link(monkeypatch, arm)

    def fix_and_press():
        arm.fail.clear()
        link.request_reenable()

    run_ticks(link, clock, 60, {10: link.request_reenable, 30: fix_and_press})
    assert not link.halted and arm.names().count("clean_error") == 2
    assert len(servo_poses(arm)) > 4


# ---------------------------------------------------------------------------------------------
# (d) shutdown turns the tool off on every path
# ---------------------------------------------------------------------------------------------

def _shutdown(monkeypatch, arm):
    link, _ = make_link(monkeypatch, arm)
    return link


def test_shutdown_turns_the_tool_off_before_stopping(monkeypatch):
    arm = FakeArm()
    _shutdown(monkeypatch, arm).shutdown()
    assert arm.names() == ["stop_lite6_gripper", "set_state", "set_mode", "set_state", "disconnect"]
    assert arm.calls[0] == ("stop_lite6_gripper", (), {"sync": False})
    assert arm.calls[1][1] == (4,)


def test_shutdown_with_the_arm_in_error(monkeypatch):
    arm = FakeArm()
    arm.error_code = 31
    link = _shutdown(monkeypatch, arm)
    link.halted = True
    link.shutdown()
    assert arm.names()[0] == "stop_lite6_gripper" and arm.names()[-1] == "disconnect"


def test_shutdown_still_disconnects_when_the_tool_off_fails(monkeypatch, capsys):
    for failure in (RuntimeError("socket closed"), 3):
        arm = FakeArm(fail={"stop_lite6_gripper": failure})
        _shutdown(monkeypatch, arm).shutdown()
        assert arm.names() == ["stop_lite6_gripper", "set_state", "set_mode", "set_state", "disconnect"]
    assert "stop_lite6_gripper" in capsys.readouterr().out


def test_shutdown_tool_off_happens_even_if_set_state_raises(monkeypatch):
    arm = FakeArm(fail={"set_state": RuntimeError("controller gone")})
    link = _shutdown(monkeypatch, arm)
    with pytest.raises(RuntimeError):
        link.shutdown()
    assert arm.names() == ["stop_lite6_gripper", "set_state", "disconnect"]
    assert link.status == "DISCONNECTED"


def test_shutdown_when_paused_stops_first_so_the_tool_off_cannot_block(monkeypatch):
    arm = FakeArm()
    arm.state = 3  # the SDK's set_tgpio_digital waits while the arm is paused
    _shutdown(monkeypatch, arm).shutdown()
    assert arm.names() == ["set_state", "stop_lite6_gripper", "set_state", "set_mode", "set_state",
                           "disconnect"]
    assert arm.calls[0][1] == (4,)


def test_shutdown_without_arm_is_a_no_op(monkeypatch):
    link = sim_bridge.RobotLink("127.0.0.1", 30)
    link.shutdown()


# ---------------------------------------------------------------------------------------------
# (e) keys in run()
# ---------------------------------------------------------------------------------------------

class _Capture:
    def __init__(self, *a, **k):
        self.n = 0

    def isOpened(self):
        return True

    def read(self):
        self.n += 1
        return True, np.zeros((48, 64, 3), np.uint8)

    def release(self):
        pass


class _Holistic:
    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def process(self, image):
        return SimpleNamespace(pose_landmarks=None, pose_world_landmarks=None,
                               left_hand_landmarks=None, right_hand_landmarks=None)


class _Link:
    instances = []

    def __init__(self, *a, **k):
        self.calls = []
        self.status = "SERVO"
        _Link.instances.append(self)

    def connect(self):
        self.calls.append("connect")

    def set_gripper(self, closed):
        pass

    def set_goal(self, *a):
        pass

    def request_reenable(self):
        self.calls.append("request_reenable")

    def shutdown(self):
        self.calls.append("shutdown")


def _run_with_keys(monkeypatch, keys, argv=()):
    _Link.instances.clear()
    seq = iter(keys)
    monkeypatch.setattr(sim_bridge, "RobotLink", _Link)
    monkeypatch.setattr(sim_bridge.cv2, "VideoCapture", _Capture)
    monkeypatch.setattr(sim_bridge.cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(sim_bridge.cv2, "waitKey", lambda *_a: next(seq))
    monkeypatch.setattr(sim_bridge.cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(sim_bridge.mp_holistic, "Holistic", _Holistic)
    monkeypatch.setattr(sys, "argv", ["sim_bridge.py", *argv])
    sim_bridge.run(sim_bridge.parse_args())
    return _Link.instances


@pytest.mark.parametrize("quit_key", [ord("q"), 27])
def test_e_requests_reenable_and_q_esc_still_quit(monkeypatch, quit_key):
    (link,) = _run_with_keys(monkeypatch, [-1, ord("e"), -1, ord("E"), quit_key, ord("e")])
    assert link.calls == ["connect", "request_reenable", "request_reenable", "shutdown"]


def test_e_in_dry_run_does_nothing(monkeypatch):
    assert _run_with_keys(monkeypatch, [ord("e"), ord("q")], ["--dry-run"]) == []


def test_help_mentions_the_reenable_key(capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["sim_bridge.py", "--help"])
    with pytest.raises(SystemExit):
        sim_bridge.parse_args()
    out = capsys.readouterr().out
    assert "e re-enables" in out and "HALTED" in out

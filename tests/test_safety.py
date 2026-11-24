"""CV4HAL-00 safety fixes: HALTED after an error, manual re-enable with resync, tool off at exit.

Ticks are servo-loop iterations of the simulated clock (30 Hz). A halt on command k happens in
tick k; presses are scheduled after a tick, so `press_at = k + 20` is ~0.67 s after the halt.
"""
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

import sim_bridge
from fakes import FakeArm
from test_robot_link import make_link, run_ticks, servo_poses

RECOVERY_CALLS = {"motion_enable", "clean_error", "clean_warn"}


def reenables(arm):
    return arm.names().count("motion_enable")


# ---------------------------------------------------------------------------------------------
# (a) an error halts the link
# ---------------------------------------------------------------------------------------------

def test_error_halts_and_nothing_is_sent_for_10_simulated_seconds(monkeypatch):
    arm = FakeArm(errors={5: (1, 31)})
    link, clock = make_link(monkeypatch, arm)
    link.set_goal([320.0, 50.0, 220.0])
    snapshot = {}

    def take():
        snapshot.update(command=link.command.copy(), orient=link.orientation_command.copy(),
                        calls=len(arm.calls))

    def move_goal():  # the operator keeps moving while the arm is halted
        link.set_goal([150.0, -140.0, 120.0], [25.0, 20.0, 40.0])

    run_ticks(link, clock, 6 + 300, {5: take, 50: move_goal})  # 300 ticks = 10 s
    assert link.halted
    assert link.status == "HALTED 1/31 - press E to re-enable"
    assert arm.calls[snapshot["calls"]:] == []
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
        15: lambda: link.set_goal(far_goal, [10.0, 0.0, 0.0]),
        30: link.request_reenable,
        60: link.request_reenable,  # a later fresh press while running normally does nothing
    }
    run_ticks(link, clock, 90, schedule)
    names = arm.names()
    assert reenables(arm) == 1 and names.count("clean_error") == 1
    i = names.index("clean_error")
    assert names[i:i + 6] == ["clean_error", "clean_warn", "motion_enable", "set_mode", "set_state",
                              "get_position"]
    assert not link.halted and link.status == "SERVO"
    after = servo_poses(arm)[6:]
    first = np.asarray(after[0])
    assert np.linalg.norm(first[:3] - np.asarray(real_pose[:3])) <= sim_bridge.MAX_STEP_MM + 1e-9
    steps = np.linalg.norm(np.diff(np.asarray(after)[:, :3], axis=0), axis=1)
    assert steps.max() <= sim_bridge.MAX_STEP_MM + 1e-9
    angle_err = np.abs(sim_bridge.wrap_angle(first[3:] - np.asarray(real_pose[3:])))
    assert angle_err.max() <= sim_bridge.MAX_ANGLE_STEP_DEG + 1e-9


def test_no_catch_up_burst_after_a_slow_reenable(monkeypatch):
    """recover() talks to the controller and takes time. The loop must not then send the missed
    ticks back-to-back (each command <= 8 mm, but a burst moves the arm faster than 8 mm per
    period; seen once in the simulator as an 8.97 mm report step)."""
    arm = FakeArm(errors={3: (1, 31)})
    link, clock = make_link(monkeypatch, arm)
    link.set_goal([400.0, 0.0, 200.0])
    original = link.recover

    def slow_recover():
        clock.now += 0.25  # ~7 periods spent talking to the controller
        return original()

    link.recover = slow_recover
    run_ticks(link, clock, 80, {25: link.request_reenable})
    assert reenables(arm) == 1
    resumed = clock.sleeps[27:]
    assert min(resumed) >= link.period * 0.99, f"burst after re-enable: sleeps {resumed[:8]}"


def test_reenable_happens_in_the_servo_thread(monkeypatch):
    arm = FakeArm(errors={2: (1, 31)})
    link, clock = make_link(monkeypatch, arm)
    recover_thread = {}
    original = link.recover

    def spy():
        recover_thread["name"] = threading.current_thread().name
        return original()

    link.recover = spy
    pressed = threading.Event()
    # the servo thread waits at tick 30 (1 s after the halt) until the main thread has pressed E
    schedule = {30: lambda: pressed.wait(timeout=5)}
    servo = threading.Thread(target=lambda: run_ticks(link, clock, 60, schedule), name="servo-under-test")
    servo.start()
    deadline = threading.Event()
    while clock.ticks < 31 and servo.is_alive():
        deadline.wait(0.001)
    link.request_reenable()  # main thread: only sets a flag
    assert arm.names().count("clean_error") == 0, "the press itself must not touch the arm"
    pressed.set()
    servo.join(timeout=5)
    assert recover_thread.get("name") == "servo-under-test"
    assert not link.halted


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
# Review H1: an early or held E must not re-enable after a new fault
# ---------------------------------------------------------------------------------------------

def test_press_in_the_fault_tick_does_not_reenable(monkeypatch):
    arm = FakeArm(errors={5: (1, 31)})
    link, clock = make_link(monkeypatch, arm)
    run_ticks(link, clock, 60, {4: link.request_reenable})  # E lands just before command 5 fails
    assert reenables(arm) == 0 and link.halted


def test_press_shortly_after_the_halt_is_ignored(monkeypatch):
    arm = FakeArm(errors={5: (1, 31)})
    link, clock = make_link(monkeypatch, arm)
    run_ticks(link, clock, 60, {8: link.request_reenable})  # 0.1 s after the halt
    assert reenables(arm) == 0 and link.halted


def test_holding_e_never_reenables_after_new_faults(monkeypatch):
    """Key repeat delivers E every frame while held. With faults at commands 5, 12 and 19 the old
    behaviour re-enabled after each one; now a held key counts as a single press."""
    arm = FakeArm(errors={5: (1, 31), 12: (1, 31), 19: (1, 31)})
    link, clock = make_link(monkeypatch, arm)
    schedule = {i: link.request_reenable for i in range(0, 200)}
    run_ticks(link, clock, 200, schedule)
    assert reenables(arm) == 0 and link.halted


def test_release_and_fresh_press_after_holding_works(monkeypatch):
    arm = FakeArm(errors={5: (1, 31)})
    link, clock = make_link(monkeypatch, arm)
    schedule = {i: link.request_reenable for i in range(0, 40)}  # held through the fault
    schedule[70] = link.request_reenable  # released at 40, pressed again 1 s later
    run_ticks(link, clock, 100, schedule)
    assert reenables(arm) == 1 and not link.halted


# ---------------------------------------------------------------------------------------------
# (c) a failed re-enable stays halted and never retries on its own
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("arm_kwargs", [
    {"fail": {"clean_error": 1}},       # raw error code from clean_error
    {"fail": {"get_position": 2}},      # position not readable
    {"sticky_error": True},             # the fault is still there after clean_error
    {"estop_latched": True},            # e-stop still pressed: set_state(0) leaves state 4
])
def test_failed_reenable_stays_halted_without_retry(monkeypatch, arm_kwargs):
    arm = FakeArm(errors={3: (1, 31)}, **arm_kwargs)
    link, clock = make_link(monkeypatch, arm)
    run_ticks(link, clock, 200, {30: link.request_reenable})
    assert link.halted and link.status.startswith("HALTED re-enable failed")
    assert arm.names().count("clean_error") == 1, "exactly one attempt, no automatic retry"
    assert len(servo_poses(arm)) == 4


def test_second_press_after_a_failure_can_succeed(monkeypatch):
    arm = FakeArm(errors={3: (1, 1)}, estop_latched=True)
    link, clock = make_link(monkeypatch, arm)

    def release_estop_and_press():
        arm.estop_latched = False
        link.request_reenable()

    run_ticks(link, clock, 120, {30: link.request_reenable, 60: release_estop_and_press})
    assert not link.halted and arm.names().count("clean_error") == 2
    assert len(servo_poses(arm)) > 4


def test_a_warning_from_clean_error_is_not_fatal(monkeypatch):
    arm = FakeArm(errors={3: (1, 31)}, fail={"clean_error": 2})
    link, clock = make_link(monkeypatch, arm)
    arm.error_code = 0
    run_ticks(link, clock, 60, {30: link.request_reenable})
    assert not link.halted


# ---------------------------------------------------------------------------------------------
# Review M1: nothing is sent once shutdown has started
# ---------------------------------------------------------------------------------------------

def test_stop_during_reenable_sends_no_command(monkeypatch):
    arm = FakeArm(errors={3: (1, 31)})
    link, clock = make_link(monkeypatch, arm)

    def stop_mid_recover(name):
        if name == "motion_enable":
            link.stop_event.set()

    arm.on_call = stop_mid_recover
    clock.on_tick = lambda i: link.request_reenable() if i == 30 else None
    link.servo_loop()
    assert len(servo_poses(arm)) == 4


# ---------------------------------------------------------------------------------------------
# (d) shutdown turns the tool off on every path
# ---------------------------------------------------------------------------------------------

SHUTDOWN = ["stop_lite6_gripper", "set_state", "set_mode", "set_state", "stop_lite6_gripper",
            "get_tgpio_output_digital", "disconnect"]


def test_shutdown_turns_the_tool_off_before_stopping(monkeypatch):
    arm = FakeArm()
    arm.outputs = [0, 1]  # suction on
    link, _ = make_link(monkeypatch, arm)
    link.shutdown()
    assert arm.names() == SHUTDOWN
    assert arm.calls[0] == ("stop_lite6_gripper", (), {"sync": False})
    assert arm.calls[1][1] == (4,)
    assert arm.outputs == [0, 0]


def test_shutdown_with_the_arm_in_error(monkeypatch):
    arm = FakeArm()
    arm.error_code = 31
    link, _ = make_link(monkeypatch, arm)
    link.halted = True
    link.shutdown()
    assert arm.names() == SHUTDOWN


@pytest.mark.parametrize("failure", [RuntimeError("socket closed"), 3])
def test_shutdown_still_stops_and_disconnects_when_the_tool_off_fails(monkeypatch, capsys, failure):
    arm = FakeArm(fail={"stop_lite6_gripper": failure})
    link, _ = make_link(monkeypatch, arm)
    link.shutdown()
    assert arm.names() == SHUTDOWN
    assert "stop_lite6_gripper" in capsys.readouterr().out


def test_shutdown_tool_off_happens_even_if_set_state_raises(monkeypatch):
    arm = FakeArm(fail={"set_state": RuntimeError("controller gone")})
    link, _ = make_link(monkeypatch, arm)
    with pytest.raises(RuntimeError):
        link.shutdown()
    assert arm.names() == ["stop_lite6_gripper", "set_state", "disconnect"]
    assert link.status == "DISCONNECTED"


def test_shutdown_when_paused_stops_first_so_the_tool_off_cannot_block(monkeypatch):
    arm = FakeArm()
    arm.state = 3  # the SDK's tool IO waits (forever) while the arm is paused
    link, _ = make_link(monkeypatch, arm)
    link.shutdown()
    assert arm.names() == ["set_state", *SHUTDOWN]
    assert arm.calls[0][1] == (4,)


def test_shutdown_when_the_pause_cannot_be_cleared_skips_the_tool_instead_of_hanging(monkeypatch, capsys):
    arm = FakeArm(stuck_paused=True)
    arm.state = 3
    link, _ = make_link(monkeypatch, arm)
    link.shutdown()  # FakeArm raises if tool IO is attempted while paused (the SDK would hang)
    assert "stop_lite6_gripper" not in arm.names() and arm.names()[-1] == "disconnect"
    assert "tool NOT turned off" in capsys.readouterr().out


def test_shutdown_when_the_pre_stop_raises_still_disconnects(monkeypatch):
    arm = FakeArm(fail={"set_state": RuntimeError("controller gone")})
    arm.state = 3
    link, _ = make_link(monkeypatch, arm)
    with pytest.raises(RuntimeError):
        link.shutdown()
    assert arm.names()[-1] == "disconnect"


def test_ctrl_c_during_the_tool_off_still_stops_then_reraises(monkeypatch):
    arm = FakeArm(fail={"stop_lite6_gripper": KeyboardInterrupt()})
    link, _ = make_link(monkeypatch, arm)
    with pytest.raises(KeyboardInterrupt):
        link.shutdown()
    assert arm.names() == SHUTDOWN


def test_shutdown_reports_outputs_still_on(monkeypatch, capsys):
    arm = FakeArm(fail={"stop_lite6_gripper": 1})
    arm.outputs = [0, 1]
    link, _ = make_link(monkeypatch, arm)
    link.shutdown()
    assert "tool outputs still on" in capsys.readouterr().out


def test_shutdown_without_arm_is_a_no_op():
    sim_bridge.RobotLink("127.0.0.1", 30).shutdown()


# ---------------------------------------------------------------------------------------------
# (e) keys in run()
# ---------------------------------------------------------------------------------------------

class _Capture:
    def __init__(self, *a, **k):
        pass

    def isOpened(self):
        return True

    def read(self):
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

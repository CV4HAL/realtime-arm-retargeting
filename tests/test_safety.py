"""CV4HAL-00 safety fixes: HALTED after an error, manual re-enable with resync, tool off at exit.

Ticks are servo-loop iterations of the simulated clock (30 Hz). A halt on command k happens in
tick k. run() reports the key read on every rendered frame; `keys()` reproduces that, one frame
per tick. E counts once the halt has been on screen for 0.5 s over more than 3 frames (16 ticks
after the halt is enough); Y must follow within 3 s (90 ticks).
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
PERSISTENT = {i: (1, 31) for i in range(3, 2000)}  # the fault comes back on every command
E, Y = ord("e"), ord("y")


def reenables(arm):
    return arm.names().count("motion_enable")


def keys(link, pressed, ticks, stall=(), actions=None):
    """One key report per frame, like run(). `pressed` maps tick -> key code (or a set of ticks per
    key via {key: iterable}); ticks in `stall` produce no frame at all (frozen vision loop)."""
    by_tick = {}
    for k, v in pressed.items():
        if isinstance(k, int) and isinstance(v, int):
            by_tick[k] = v
        else:
            for t in v:
                by_tick[t] = k
    stall = set(stall)
    schedule = {}
    for i in range(ticks):
        acts = []
        if i not in stall:
            acts.append((lambda key: (lambda: link.request_reenable(key)))(by_tick.get(i)))
        if actions and i in actions:
            acts.append(actions[i])
        if acts:
            schedule[i] = (lambda fns: (lambda: [f() for f in fns]))(acts)
    return schedule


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
    assert link.status == "HALTED 1/31 - press E then Y"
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


def test_a_crash_in_the_servo_thread_is_visible(monkeypatch, capsys):
    arm = FakeArm()
    arm.set_servo_cartesian = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("socket"))
    link, clock = make_link(monkeypatch, arm)
    with pytest.raises(RuntimeError):
        run_ticks(link, clock, 10)
    assert link.halted and link.status.startswith("SERVO THREAD STOPPED")
    assert "servo thread stopped" in capsys.readouterr().out


# ---------------------------------------------------------------------------------------------
# (b) manual re-enable: E then Y, once, in the servo thread, without a jump
# ---------------------------------------------------------------------------------------------

def test_reenable_runs_once_and_resyncs_to_the_real_pose(monkeypatch):
    real_pose = [262.0, 18.0, 191.0, 179.0, 3.0, -4.0]
    arm = FakeArm(errors={5: (1, 31)}, pose=real_pose)
    link, clock = make_link(monkeypatch, arm)
    link.set_goal([300.0, 0.0, 200.0])
    far_goal = np.array([262.0 + 150.0, 18.0, 191.0])  # 150 mm away from where the arm is
    schedule = keys(link, {30: E, 33: Y, 100: E, 103: Y}, 150,  # the second pair: not halted
                    actions={15: lambda: link.set_goal(far_goal, [10.0, 0.0, 0.0])})
    run_ticks(link, clock, 150, schedule)
    names = arm.names()
    assert reenables(arm) == 1 and names.count("clean_error") == 1
    i = names.index("clean_error")
    assert names[i:i + 7] == ["clean_error", "clean_warn", "motion_enable", "set_mode", "set_state",
                              "get_position", "get_err_warn_code"]
    assert not link.halted and link.status == "SERVO"
    after = servo_poses(arm)[6:]
    first = np.asarray(after[0])
    assert np.linalg.norm(first[:3] - np.asarray(real_pose[:3])) <= sim_bridge.MAX_STEP_MM + 1e-9
    steps = np.linalg.norm(np.diff(np.asarray(after)[:, :3], axis=0), axis=1)
    assert steps.max() <= sim_bridge.MAX_STEP_MM + 1e-9
    angle_err = np.abs(sim_bridge.wrap_angle(first[3:] - np.asarray(real_pose[3:])))
    assert angle_err.max() <= sim_bridge.MAX_ANGLE_STEP_DEG + 1e-9


def test_status_prompts_for_y_after_e(monkeypatch):
    arm = FakeArm(errors={5: (1, 31)})
    link, clock = make_link(monkeypatch, arm)
    seen = {}
    schedule = keys(link, {30: E}, 60, actions={40: lambda: seen.setdefault("s", link.status)})
    run_ticks(link, clock, 60, schedule)
    assert seen["s"] == "HALTED 1/31 - press Y to confirm"
    assert link.status == "HALTED 1/31 - press Y to confirm"
    link.stop_event.clear()
    run_ticks(link, clock, 200, keys(link, {}, 200))  # 3 s pass: back to the E prompt
    assert link.status == "HALTED 1/31 - press E then Y"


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
    run_ticks(link, clock, 120, keys(link, {30: E, 33: Y}, 120))
    assert reenables(arm) == 1
    resumed = clock.sleeps[35:]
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
    # frames with no key are drawn until tick 40; then the servo thread waits for the main thread
    schedule = keys(link, {}, 40)
    schedule[40] = lambda: pressed.wait(timeout=5)
    servo = threading.Thread(target=lambda: run_ticks(link, clock, 80, schedule), name="servo-under-test")
    servo.start()
    gate = threading.Event()
    while clock.ticks < 41 and servo.is_alive():
        gate.wait(0.001)
    link.request_reenable(E)  # main thread: only records
    link.request_reenable(Y)
    assert arm.names().count("clean_error") == 0, "the key presses must not touch the arm"
    pressed.set()
    servo.join(timeout=5)
    assert recover_thread.get("name") == "servo-under-test"
    assert not link.halted


def test_key_reports_never_touch_the_arm(monkeypatch):
    arm = FakeArm()
    link, clock = make_link(monkeypatch, arm)
    link.halted, link.halt_id = True, 1
    for _ in range(10):
        clock.now += 0.1
        link.request_reenable(None)
    link.request_reenable(E)
    link.request_reenable(Y)
    assert link.reenable_event.is_set() and arm.calls == []


def test_e_then_y_while_running_normally_changes_nothing(monkeypatch):
    arm = FakeArm()
    link, clock = make_link(monkeypatch, arm)
    link.set_goal([300.0, 0.0, 200.0])
    run_ticks(link, clock, 20, keys(link, {5: E, 7: Y}, 20))
    assert not RECOVERY_CALLS & set(arm.names())
    assert len(servo_poses(arm)) == 20


# ---------------------------------------------------------------------------------------------
# Review H1 / M1: only a deliberate E then Y, after HALTED was on screen, re-enables
# ---------------------------------------------------------------------------------------------

def test_keys_pressed_before_the_fault_do_not_count(monkeypatch):
    arm = FakeArm(errors={5: (1, 31)})
    link, clock = make_link(monkeypatch, arm)
    run_ticks(link, clock, 100, keys(link, {3: E, 4: Y}, 100))
    assert reenables(arm) == 0 and link.halted


def test_e_too_soon_after_the_halt_is_ignored_and_says_so(monkeypatch, capsys):
    arm = FakeArm(errors={5: (1, 31)})
    link, clock = make_link(monkeypatch, arm)
    run_ticks(link, clock, 100, keys(link, {7: E, 10: Y}, 100))
    assert reenables(arm) == 0 and link.halted
    out = capsys.readouterr().out
    assert "E ignored" in out and "Y ignored" in out


def test_y_alone_or_y_too_late_does_not_reenable(monkeypatch):
    arm = FakeArm(errors={5: (1, 31)})
    link, clock = make_link(monkeypatch, arm)
    run_ticks(link, clock, 300, keys(link, {40: Y, 60: E, 160: Y}, 300))  # Y 3.3 s after E
    assert reenables(arm) == 0 and link.halted


@pytest.mark.parametrize("held", [E, Y])
def test_one_key_held_down_never_reenables(monkeypatch, held):
    arm = FakeArm(errors={5: (1, 31), 12: (1, 31), 19: (1, 31)})
    link, clock = make_link(monkeypatch, arm)
    run_ticks(link, clock, 400, keys(link, {held: range(400)}, 400))
    assert reenables(arm) == 0 and link.halted


def test_e_held_with_one_y_reenables_once_even_if_the_fault_returns(monkeypatch):
    """With the fault still there, the arm halts again right after the re-enable. E keeps
    repeating (it re-arms), but nothing re-enables until Y is pressed again."""
    arm = FakeArm(errors=PERSISTENT)
    link, clock = make_link(monkeypatch, arm)
    events = {E: [t for t in range(30, 400) if t != 40], Y: [40]}
    run_ticks(link, clock, 400, keys(link, events, 400))
    assert reenables(arm) == 1 and link.halted


def test_y_held_after_one_e_reenables_once_even_if_the_fault_returns(monkeypatch):
    arm = FakeArm(errors=PERSISTENT)
    link, clock = make_link(monkeypatch, arm)
    run_ticks(link, clock, 400, keys(link, {E: [30], Y: range(35, 400)}, 400))
    assert reenables(arm) == 1


def test_keys_queued_while_the_window_was_frozen_do_not_count(monkeypatch):
    """The fault happens while the vision loop is stalled; E and Y queued during the stall are
    read on the first frames after it, before HALTED could have been seen."""
    arm = FakeArm(errors={5: (1, 31)})
    link, clock = make_link(monkeypatch, arm)
    run_ticks(link, clock, 150, keys(link, {61: E, 62: Y}, 150, stall=range(2, 61)))
    assert reenables(arm) == 0 and link.halted


def test_an_arm_from_an_earlier_halt_does_not_carry_over(monkeypatch):
    arm = FakeArm(errors={5: (1, 31)}, fail={"clean_error": 1})
    link, clock = make_link(monkeypatch, arm)

    def fix():
        arm.fail.clear()

    # E then Y fails (clean_error), the fault is fixed, then a lone Y must not re-enable
    run_ticks(link, clock, 200, keys(link, {30: E, 33: Y, 90: Y}, 200, actions={60: fix}))
    assert link.halted and arm.names().count("clean_error") == 1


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
    run_ticks(link, clock, 300, keys(link, {30: E, 33: Y}, 300))
    assert link.halted and link.status.startswith("HALTED re-enable failed")
    assert link.status.endswith("press E then Y")
    assert arm.names().count("clean_error") == 1, "exactly one attempt, no automatic retry"
    assert len(servo_poses(arm)) == 4


def test_paused_after_reenable_is_a_failure(monkeypatch):
    arm = FakeArm(errors={3: (1, 31)})
    link, clock = make_link(monkeypatch, arm)
    original = arm.set_state

    def to_pause(state):
        code = original(state)
        if state == 0:
            arm.state = 3
        return code

    arm.set_state = to_pause
    run_ticks(link, clock, 120, keys(link, {30: E, 33: Y}, 120))
    assert link.halted and len(servo_poses(arm)) == 4


def test_second_attempt_after_a_failure_can_succeed(monkeypatch):
    arm = FakeArm(errors={3: (1, 1)}, estop_latched=True)
    link, clock = make_link(monkeypatch, arm)
    schedule = keys(link, {30: E, 33: Y, 80: E, 83: Y}, 160,
                    actions={60: lambda: setattr(arm, "estop_latched", False)})
    run_ticks(link, clock, 160, schedule)
    assert not link.halted and arm.names().count("clean_error") == 2
    assert len(servo_poses(arm)) > 4


def test_keys_during_a_slow_reenable_cannot_chain_a_second_attempt(monkeypatch):
    """Review M1: E then Y pressed again while a failing re-enable is still talking to the
    controller must not start a second attempt the moment the first one fails."""
    arm = FakeArm(errors={3: (1, 31)}, sticky_error=True)
    link, clock = make_link(monkeypatch, arm)
    seen = {}

    def during(name):
        if name == "motion_enable":  # the vision thread keeps drawing while recover() runs
            seen.setdefault("status", link.status)
            clock.now += 0.6
            link.request_reenable(E)
            clock.now += 0.1
            link.request_reenable(Y)

    arm.on_call = during
    run_ticks(link, clock, 200, keys(link, {30: E, 33: Y}, 200))
    assert seen["status"] == "HALTED - re-enabling..."
    assert arm.names().count("clean_error") == 1
    assert link.halted and link.status.startswith("HALTED re-enable failed")


def test_after_a_failed_reenable_the_failure_must_be_seen_first(monkeypatch):
    arm = FakeArm(errors={3: (1, 31)}, sticky_error=True)
    link, clock = make_link(monkeypatch, arm)
    # failure at tick 33; E at 35 is too soon to have read "re-enable failed"
    run_ticks(link, clock, 120, keys(link, {30: E, 33: Y, 35: E, 37: Y}, 120))
    assert arm.names().count("clean_error") == 1


def test_a_held_key_is_reported_once(monkeypatch, capsys):
    arm = FakeArm(errors={3: (1, 31)})
    link, clock = make_link(monkeypatch, arm)
    run_ticks(link, clock, 120, keys(link, {Y: range(10, 100)}, 120))
    assert capsys.readouterr().out.count("Y ignored") == 1


def test_a_warning_from_clean_error_is_not_fatal(monkeypatch):
    arm = FakeArm(errors={3: (1, 31)}, fail={"clean_error": 2})
    link, clock = make_link(monkeypatch, arm)
    run_ticks(link, clock, 100, keys(link, {30: E, 33: Y}, 100))
    assert not link.halted


# ---------------------------------------------------------------------------------------------
# Review M1 / M2 / L2 / L7: nothing is sent, and no re-enable continues, once shutdown started
# ---------------------------------------------------------------------------------------------

def test_stop_during_reenable_abandons_it_and_sends_nothing(monkeypatch):
    arm = FakeArm(errors={3: (1, 31)})
    link, clock = make_link(monkeypatch, arm)

    def stop_mid_recover(name):
        if name == "clean_warn":
            link.stop_event.set()

    arm.on_call = stop_mid_recover
    run_ticks(link, clock, 200, keys(link, {30: E, 33: Y}, 200))
    names = arm.names()
    assert "clean_warn" in names and "motion_enable" not in names and "set_mode" not in names
    assert len(servo_poses(arm)) == 4


def test_no_reenable_starts_after_shutdown_began(monkeypatch):
    arm = FakeArm(errors={3: (1, 31)})
    link, clock = make_link(monkeypatch, arm)

    def confirm_then_stop():
        link.request_reenable(Y)
        link.stop_event.set()

    run_ticks(link, clock, 200, keys(link, {30: E}, 200, actions={33: confirm_then_stop}))
    assert reenables(arm) == 0


def test_no_command_is_sent_once_stop_is_set(monkeypatch):
    arm = FakeArm()
    link, clock = make_link(monkeypatch, arm)
    real_step = sim_bridge.limit_step
    count = {"n": 0}

    def step_then_stop(*a, **k):
        count["n"] += 1
        if count["n"] == 21:  # first limit_step of tick 10
            link.stop_event.set()
        return real_step(*a, **k)

    monkeypatch.setattr(sim_bridge, "limit_step", step_then_stop)
    run_ticks(link, clock, 50)
    assert len(servo_poses(arm)) == 10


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


def test_shutdown_with_the_arm_in_error_is_quiet_when_it_worked(monkeypatch, capsys):
    """With an uncleared error the controller answers 1 to tool IO but executes it."""
    arm = FakeArm()
    arm.error_code = 31
    arm.outputs = [0, 1]
    link, _ = make_link(monkeypatch, arm)
    link.halted = True
    link.shutdown()
    assert arm.names() == SHUTDOWN and arm.outputs == [0, 0]
    assert "[safety]" not in capsys.readouterr().out


def test_shutdown_in_error_still_reports_outputs_left_on(monkeypatch, capsys):
    arm = FakeArm(fail={"stop_lite6_gripper": 9})
    arm.error_code = 31
    arm.outputs = [0, 1]
    link, _ = make_link(monkeypatch, arm)
    link.shutdown()
    out = capsys.readouterr().out
    assert "returned 9" in out and "tool outputs still on" in out


@pytest.mark.parametrize("failure", [RuntimeError("socket closed"), 3])
def test_shutdown_still_stops_and_disconnects_when_the_tool_off_fails(monkeypatch, capsys, failure):
    arm = FakeArm(fail={"stop_lite6_gripper": failure})
    link, _ = make_link(monkeypatch, arm)
    if isinstance(failure, BaseException):
        with pytest.raises(type(failure)):
            link.shutdown()
    else:
        link.shutdown()
    assert arm.names() == SHUTDOWN
    assert "tool off" in capsys.readouterr().out or failure == 3


def test_shutdown_runs_every_step_even_if_set_state_raises(monkeypatch):
    arm = FakeArm(fail={"set_state": RuntimeError("controller gone")})
    link, _ = make_link(monkeypatch, arm)
    with pytest.raises(RuntimeError):
        link.shutdown()
    assert arm.names() == SHUTDOWN
    assert link.status == "DISCONNECTED"


def test_shutdown_when_paused_stops_first_so_the_tool_off_cannot_block(monkeypatch):
    arm = FakeArm()
    arm.state = 3  # the SDK's tool IO waits (forever) while the arm is paused
    link, _ = make_link(monkeypatch, arm)
    link.shutdown()
    assert arm.names() == ["set_state", *SHUTDOWN]
    assert arm.calls[0][1] == (4,)


def test_shutdown_turns_the_tool_off_if_the_pause_clears_later(monkeypatch, capsys):
    """Review L1: the first stop did not clear the pause, a later one did: the tool still goes off."""
    arm = FakeArm(stuck_paused=True)
    arm.state = 3
    original = arm.set_mode

    def release(mode):
        arm.stuck_paused = False
        return original(mode)

    arm.set_mode = release
    link, _ = make_link(monkeypatch, arm)
    link.shutdown()
    assert arm.names().count("stop_lite6_gripper") == 1
    assert "pause cleared" in capsys.readouterr().out


def test_shutdown_when_the_pause_cannot_be_cleared_skips_the_tool_instead_of_hanging(monkeypatch, capsys):
    arm = FakeArm(stuck_paused=True)
    arm.state = 3
    link, _ = make_link(monkeypatch, arm)
    link.shutdown()  # FakeArm raises if tool IO is attempted while paused (the SDK would hang)
    assert "stop_lite6_gripper" not in arm.names() and arm.names()[-1] == "disconnect"
    assert "tool NOT turned off" in capsys.readouterr().out


@pytest.mark.parametrize("failure", [RuntimeError("controller gone"), KeyboardInterrupt()])
def test_shutdown_when_the_pre_stop_fails_still_disconnects(monkeypatch, failure):
    arm = FakeArm(fail={"set_state": failure})
    arm.state = 3
    link, _ = make_link(monkeypatch, arm)
    with pytest.raises(type(failure)):
        link.shutdown()
    assert "stop_lite6_gripper" not in arm.names() and arm.names()[-1] == "disconnect"


@pytest.mark.parametrize("step", ["stop_lite6_gripper", "set_mode", "disconnect"])
def test_ctrl_c_at_any_step_still_runs_the_rest_then_reraises(monkeypatch, step):
    arm = FakeArm(fail={step: KeyboardInterrupt()})
    link, _ = make_link(monkeypatch, arm)
    with pytest.raises(KeyboardInterrupt):
        link.shutdown()
    assert arm.names() == SHUTDOWN


def test_ctrl_c_while_waiting_for_the_servo_thread_still_shuts_down(monkeypatch):
    arm = FakeArm()
    arm.outputs = [0, 1]
    link, _ = make_link(monkeypatch, arm)

    class Interrupting:
        def join(self, timeout=None):
            raise KeyboardInterrupt

        def is_alive(self):
            return False

    link.thread = Interrupting()
    with pytest.raises(KeyboardInterrupt):
        link.shutdown()
    assert arm.names() == SHUTDOWN and arm.outputs == [0, 0]


def test_shutdown_warns_when_outputs_cannot_be_read(monkeypatch, capsys):
    arm = FakeArm(fail={"get_tgpio_output_digital": RuntimeError("x")})
    arm.get_tgpio_output_digital = lambda ionum=None: (_ for _ in ()).throw(RuntimeError("x"))
    link, _ = make_link(monkeypatch, arm)
    with pytest.raises(RuntimeError):
        link.shutdown()
    assert "could not read the tool outputs back" in capsys.readouterr().out


def test_shutdown_repeats_the_stop_if_a_reenable_was_still_running(monkeypatch, capsys):
    arm = FakeArm()
    link, _ = make_link(monkeypatch, arm)

    class StillRunning:
        joins = 0

        def join(self, timeout=None):
            StillRunning.joins += 1

        def is_alive(self):
            return True

    link.thread = StillRunning()
    link.shutdown()
    assert StillRunning.joins == 2
    assert arm.names() == ["stop_lite6_gripper", "set_state", "set_mode", "set_state",
                           "set_state", "set_mode", "set_state", "stop_lite6_gripper",
                           "get_tgpio_output_digital", "disconnect"]
    assert "servo thread still running" in capsys.readouterr().out


def test_shutdown_without_arm_is_a_no_op():
    sim_bridge.RobotLink("127.0.0.1", 30).shutdown()


# ---------------------------------------------------------------------------------------------
# (e) keys and exit order in run()
# ---------------------------------------------------------------------------------------------

class _Capture:
    order = None
    fail_release = False

    def __init__(self, *a, **k):
        pass

    def isOpened(self):
        return True

    def read(self):
        return True, np.zeros((48, 64, 3), np.uint8)

    def get(self, prop):
        return 0.0

    def release(self):
        if _Capture.order is not None:
            _Capture.order.append("cap.release")
        if _Capture.fail_release:
            raise RuntimeError("camera driver")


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

    def request_reenable(self, key=None):
        self.calls.append(key)

    def shutdown(self):
        self.calls.append("shutdown")
        if _Capture.order is not None:
            _Capture.order.append("shutdown")


def _run_with_keys(monkeypatch, keys_seq, argv=()):
    _Link.instances.clear()
    seq = iter(keys_seq)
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
def test_every_frame_reports_its_key_and_q_esc_still_quit(monkeypatch, quit_key):
    (link,) = _run_with_keys(monkeypatch, [-1, ord("e"), -1, ord("y"), quit_key, ord("e")])
    assert link.calls == ["connect", 255, ord("e"), 255, ord("y"), "shutdown"]


def test_e_in_dry_run_does_nothing(monkeypatch):
    assert _run_with_keys(monkeypatch, [ord("e"), ord("q")], ["--dry-run"]) == []


def test_robot_shuts_down_before_the_camera_is_released(monkeypatch):
    _Capture.order = []
    _Capture.fail_release = True
    try:
        with pytest.raises(RuntimeError, match="camera driver"):
            _run_with_keys(monkeypatch, [ord("q")])
        assert _Capture.order == ["shutdown", "cap.release"]
    finally:
        _Capture.order = None
        _Capture.fail_release = False


def test_help_mentions_the_reenable_key(capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["sim_bridge.py", "--help"])
    with pytest.raises(SystemExit):
        sim_bridge.parse_args()
    out = capsys.readouterr().out
    assert "press e, then y" in out and "HALTED" in out

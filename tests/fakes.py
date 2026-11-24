"""Test doubles for the robot link: a fake xArm and a simulated clock. Test-only."""
import numpy as np


class SimClock:
    """Stands in for the `time` module inside sim_bridge.

    perf_counter() returns simulated seconds; sleep() advances them. `on_tick` is called after
    every sleep, i.e. once per servo-loop iteration, with the iteration index.
    """

    def __init__(self, start=1000.0):
        self.now = start
        self.ticks = 0
        self.sleeps = []
        self.on_tick = None

    def perf_counter(self):
        return self.now

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(max(0.0, seconds))
        self.now += max(0.0, seconds)
        tick = self.ticks
        self.ticks += 1
        if self.on_tick is not None:
            self.on_tick(tick)


class FakeArm:
    """xarm.wrapper.XArmAPI stand-in that records every call in order.

    `errors` maps a servo-command index to (return code, error_code) for that command.
    `pose` is what get_position() returns; `fail` maps a method name to a return code or an
    exception to raise from it.
    `sticky_error`: clean_error() returns 0 but the error stays (the fault is still there).
    `estop_latched`: set_state(0) leaves the arm stopped (state 4), like a pressed e-stop.
    `stuck_paused`: set_state(4) does not take the arm out of pause (state 3).
    Like the SDK, tool IO blocks while the arm is paused; here it raises instead of hanging. And
    like the controller, tool IO and the output read-back answer 1 while an error is uncleared
    (the command is still executed).
    """

    def __init__(self, pose=(250.0, 0.0, 200.0, 180.0, 0.0, 0.0), errors=None, fail=None,
                 sticky_error=False, estop_latched=False, stuck_paused=False):
        self.calls = []
        self.pose = list(pose)
        self.errors = dict(errors or {})
        self.fail = dict(fail or {})
        self.connected = True
        self.error_code = 0
        self.warn_code = 0
        self.state = 0
        self.mode = 1
        self.servo_count = 0
        self.outputs = [0, 0]
        self.sticky_error = sticky_error
        self.estop_latched = estop_latched
        self.stuck_paused = stuck_paused
        self.on_call = None

    def _call(self, name, *args, **kwargs):
        self.calls.append((name, args, kwargs))
        if self.on_call is not None:
            self.on_call(name)
        outcome = self.fail.get(name)
        if isinstance(outcome, BaseException) or (isinstance(outcome, type) and issubclass(outcome, BaseException)):
            raise outcome
        return 0 if outcome is None else outcome

    def names(self):
        return [c[0] for c in self.calls]

    # motion / state
    def set_servo_cartesian(self, mvpose, **kwargs):
        index = self.servo_count
        self.servo_count += 1
        self.calls.append(("set_servo_cartesian", (list(np.asarray(mvpose, dtype=float)),), kwargs))
        code, error = self.errors.get(index, (0, self.error_code))
        self.error_code = error
        return code

    def clean_error(self):
        code = self._call("clean_error")
        if code in (0, 2) and not self.sticky_error:  # 2 = a warning is present; the error clears
            self.error_code = 0
        return code

    def clean_warn(self):
        return self._call("clean_warn")

    def motion_enable(self, enable=True, servo_id=None):
        return self._call("motion_enable", enable=enable)

    def set_mode(self, mode):
        self.mode = mode
        return self._call("set_mode", mode)

    def set_state(self, state):
        code = self._call("set_state", state)
        if self.state == 3 and self.stuck_paused:
            return code
        if state == 0 and self.estop_latched:
            self.state = 4
        else:
            self.state = state
        return code

    def get_position(self, is_radian=None):
        outcome = self.fail.get("get_position")
        self.calls.append(("get_position", (), {}))
        if isinstance(outcome, BaseException):
            raise outcome
        if outcome:
            return outcome, list(self.pose)
        return 0, list(self.pose)

    # tool
    def _tool(self, name, outputs, sync):
        if self.state == 3:
            raise AssertionError(f"{name} while paused: the real SDK would block forever here")
        code = self._call(name, sync=sync)
        if code == 0:
            self.outputs = list(outputs)
            return 1 if self.error_code else 0
        return code

    def open_lite6_gripper(self, sync=True):
        return self._tool("open_lite6_gripper", [1, 0], sync)

    def close_lite6_gripper(self, sync=True):
        return self._tool("close_lite6_gripper", [0, 1], sync)

    def stop_lite6_gripper(self, sync=True):
        return self._tool("stop_lite6_gripper", [0, 0], sync)

    def get_tgpio_output_digital(self, ionum=None):
        self.calls.append(("get_tgpio_output_digital", (), {}))
        return (1 if self.error_code else 0), list(self.outputs)

    def get_err_warn_code(self, show=False):
        self.calls.append(("get_err_warn_code", (), {}))
        return 0, [self.error_code, self.warn_code]

    def disconnect(self):
        self.connected = False
        return self._call("disconnect")

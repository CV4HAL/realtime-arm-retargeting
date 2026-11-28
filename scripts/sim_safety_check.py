"""Simulator check of the CV4HAL-00 safety fixes. Simulator only: the IP is fixed to 127.0.0.1.

    .venv\\Scripts\\python scripts\\sim_safety_check.py        (Windows)
    .venv/bin/python scripts/sim_safety_check.py               (Linux / macOS)

Start the simulator first (./run.sh sim-up). No camera: RobotLink is driven directly with a
scripted, moving goal, the way run() drives it from the tracking.

(i)   servo starts and follows a moving goal
(ii)  a second XArmAPI connection calls emergency_stop()
(iii) the link goes HALTED and, for 5 s, the reported pose moves at most 0.5 mm while the goal
      keeps moving (no automatic recovery, no drift)
(iv)  E then Y (as run() reports them, one key per rendered frame): the link re-enables, the
      first command is within 8 mm of the real pose, no command step is over 8 mm, and the first
      second after re-enabling holds no catch-up burst (at most SERVO_RATE_HZ + 2 commands).
      The largest step between consecutive reported poses (the controller's 100 Hz stream, port
      30003) is printed for information only: the simulator alone shows steps of 8.3 and 20.5 mm
      during normal saturated servoing with every command <= 8 mm (host load bunches commands
      and reports), so it cannot judge the bridge. Re-enabling the simulator takes less than one
      period, so the script makes recover() take RECOVER_DELAY_S longer, as on a real controller;
      otherwise a catch-up burst could not show here.
(v)   shutdown() leaves tool outputs 0 and 1 at 0, read from the second connection. The SDK skips
      tool IO for simulation robots, so this script turns that check off on its own connections
      (product code untouched). If the simulator still does not expose the outputs, (v) is
      reported as VERIFY ON HARDWARE.

Prints one JSON document; exit code 0 only if (i)-(iv) pass.
"""
import json
import math
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
from xarm.wrapper import XArmAPI  # noqa: E402

import sim_bridge  # noqa: E402

SIM_IP = "127.0.0.1"
PERIOD_S = 1.0 / sim_bridge.SERVO_RATE_HZ
# Comparison resolution, not a margin: the first-command check compares a pose read by the
# bridge's connection with one read by the monitor connection (the SDK rounds positions and the
# reports are fp32). Measured differences are ~1e-5 mm; anything above 0.01 mm is real motion.
RESOLUTION_MM = 0.01
LIMIT_MM = sim_bridge.MAX_STEP_MM + RESOLUTION_MM
RECOVER_DELAY_S = 0.25  # ~7 periods


class GoalMover(threading.Thread):
    """Moves the goal around the box like an operator would (or far away, to provoke a jump)."""

    def __init__(self, link):
        super().__init__(daemon=True)
        self.link = link
        self.stop_event = threading.Event()
        self.offset = np.zeros(3)

    def run(self):
        t0 = time.perf_counter()
        while not self.stop_event.is_set():
            t = time.perf_counter() - t0
            goal = sim_bridge.BOX_CENTER_MM + np.array([60 * math.sin(t), 80 * math.sin(0.7 * t), 40 * math.cos(t)])
            self.link.set_goal(goal + self.offset)
            time.sleep(1 / 30)


class ReportedPoses:
    """Every pose the controller reports on its 100 Hz stream (30003), via a second XArmAPI."""

    def __init__(self, arm):
        self.samples = []
        self.lock = threading.Lock()
        arm.register_report_location_callback(self._on_report, report_cartesian=True, report_joints=False)

    def _on_report(self, msg):
        with self.lock:
            self.samples.append((time.perf_counter(), np.asarray(msg["cartesian"][:3], dtype=float)))

    def between(self, t0, t1):
        with self.lock:
            return [s for s in self.samples if t0 <= s[0] <= t1]


def max_consecutive_step(samples):
    if len(samples) < 2:
        return None
    p = np.vstack([s[1] for s in samples])
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).max())


def sample_poses(arm, seconds, hz=100):
    out = []
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        code, pose = arm.get_position()
        if code == 0:
            out.append((time.perf_counter(), np.asarray(pose[:3], dtype=float)))
        time.sleep(1 / hz)
    return out


def press_e_then_y(link, fps=30):
    """What run() does when the operator presses E then Y: one report per rendered frame."""
    for _ in range(int(0.7 * fps)):  # HALTED on screen for 0.7 s before E
        link.request_reenable(None)
        time.sleep(1 / fps)
    link.request_reenable(ord("e"))
    for _ in range(5):
        time.sleep(1 / fps)
        link.request_reenable(None)
    time.sleep(1 / fps)
    link.request_reenable(ord("y"))


def wait_for(predicate, timeout):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def main():
    result = {"sim_ip": SIM_IP}
    link = sim_bridge.RobotLink(SIM_IP, sim_bridge.SERVO_RATE_HZ)
    monitor = XArmAPI(SIM_IP, report_type="real")  # 100 Hz report stream for the pose checks
    reports = ReportedPoses(monitor)
    mover = None
    try:
        link.connect()
        commands = []
        real_send = link.arm.set_servo_cartesian

        def recording_send(mvpose, **kwargs):  # script-side spy, product code untouched
            commands.append((time.perf_counter(), np.asarray(mvpose[:3], dtype=float)))
            return real_send(mvpose, **kwargs)

        link.arm.set_servo_cartesian = recording_send

        # (i) servo follows a moving goal
        mover = GoalMover(link)
        mover.start()
        t_i = time.perf_counter()
        moving = sample_poses(monitor, 3.0, hz=20)
        travel = float(np.linalg.norm(moving[-1][1] - moving[0][1])) if moving else 0.0
        baseline = max_consecutive_step(reports.between(t_i, time.perf_counter()))
        result["i_servo"] = {"status": link.status, "reported_travel_mm": round(travel, 2),
                             "commands": len(commands),
                             "info_max_consecutive_report_step_mm":
                                 None if baseline is None else round(baseline, 3),
                             "pass": link.status == "SERVO" and travel > 5 and len(commands) > 60}

        # (ii) e-stop from another connection
        monitor.emergency_stop()
        halted = wait_for(lambda: link.halted, 3.0)
        result["ii_estop"] = {"monitor_state": monitor.state, "link_status": link.status, "pass": halted}

        # (iii) halted: 5 s without motion, while the goal keeps moving (and then jumps 150 mm away)
        sent_before = len(commands)
        frozen_command = link.command.copy()
        mover.offset = np.array([0.0, 150.0, 0.0])
        still = sample_poses(monitor, 5.0, hz=20)
        drift = max(float(np.linalg.norm(s[1] - still[0][1])) for s in still) if still else None
        result["iii_halted"] = {
            "status": link.status, "max_drift_mm": None if drift is None else round(drift, 3),
            "commands_sent_while_halted": len(commands) - sent_before,
            "command_frozen": bool(np.array_equal(link.command, frozen_command)),
            "pass": bool(link.halted and drift is not None and drift <= 0.5
                         and len(commands) == sent_before and np.array_equal(link.command, frozen_command)),
        }

        # (iv) manual re-enable, no jump
        _, before = monitor.get_position()
        before = np.asarray(before[:3], dtype=float)
        real_recover = link.recover

        def slow_recover():  # script-side, product code untouched
            time.sleep(RECOVER_DELAY_S)
            return real_recover()

        link.recover = slow_recover
        t_req = time.perf_counter()
        press_e_then_y(link)
        reenabled = wait_for(lambda: not link.halted, 3.0)
        time.sleep(1.0)
        after = reports.between(t_req, time.perf_counter())
        first_cmd = next((c for t, c in commands[sent_before:]), None)
        cmds = [c for _, c in commands[sent_before:]]
        steps = [float(np.linalg.norm(b - a)) for a, b in zip(cmds, cmds[1:])]
        jump_first = None if first_cmd is None else float(np.linalg.norm(first_cmd - before))
        worst = max_consecutive_step(after)
        times = [t for t, _ in commands[sent_before:]]
        first_second = [t for t in times if times and t <= times[0] + 1.0]
        burst_ok = bool(times) and len(first_second) <= sim_bridge.SERVO_RATE_HZ + 2
        result["iv_reenable"] = {
            "reenabled": reenabled, "status": link.status, "monitor_state": monitor.state,
            "first_command_to_real_pose_mm": None if jump_first is None else round(jump_first, 4),
            "max_command_step_mm": round(max(steps), 4) if steps else None,
            "commands_in_first_second": len(first_second),
            "max_burst_commands": sim_bridge.SERVO_RATE_HZ + 2,
            "info_max_consecutive_report_step_mm": None if worst is None else round(worst, 4),
            "reports_in_first_second": len(after),
            "limit_mm": LIMIT_MM,
            "pass": bool(reenabled and jump_first is not None and jump_first <= LIMIT_MM
                         and steps and all(s <= LIMIT_MM for s in steps) and burst_ok),
        }

        # (v) tool outputs after shutdown
        mover.stop_event.set()
        for arm in (link.arm, monitor):
            arm._check_simulation_mode = False  # script only: let tool IO reach the simulator
        link.set_gripper(True)
        time.sleep(0.5)
        code_closed, outputs_closed = monitor.get_tgpio_output_digital()
        link.shutdown()
        time.sleep(0.5)
        code_after, outputs_after = monitor.get_tgpio_output_digital()
        exposed = code_closed == 0 and list(outputs_closed[:2]) == [0, 1]
        if exposed:
            ok = code_after == 0 and list(outputs_after[:2]) == [0, 0]
            verdict = "PASS" if ok else "FAIL"
        else:
            verdict = "VERIFY ON HARDWARE"
        result["v_tool_off"] = {"outputs_while_closed": [code_closed, list(outputs_closed)],
                                "outputs_after_shutdown": [code_after, list(outputs_after)],
                                "simulator_exposes_outputs": exposed, "verdict": verdict}
    finally:
        if mover is not None:
            mover.stop_event.set()
        if link.arm is not None and link.arm.connected:
            link.shutdown()
        monitor.disconnect()

    result["pass"] = all(result.get(k, {}).get("pass") for k in ("i_servo", "ii_estop", "iii_halted", "iv_reenable"))
    print(json.dumps(result, indent=2, default=str))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())

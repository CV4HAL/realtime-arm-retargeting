"""Gate 2 check against the UFACTORY simulator (never a real arm: the IP is fixed to 127.0.0.1).

    .venv\\Scripts\\python tests\\sim\\gate2.py [--seconds 60] [--out sessions]

A. At rest: report rates on 30003/30002 and the parsed pose against XArmAPI.get_position().
B. A recorded bridge session of --seconds driven by the scripted fake operator (tests/fakes.py),
   paced at 30 fps, with the real RobotLink and RobotObserver talking to the simulator.
C. The session folder: the six files, row counts, drops, and stream rates from the CSVs. The
   servo loop must hold >= 90 % of its rate with no halt: telemetry must not slow it down.
   Run it on an otherwise idle machine (a busy host slows the simulator's replies until the SDK
   times out, code 3, and the bridge halts as designed).

Prints one JSON document; exit code 0 only if every check passes.
"""
import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "src"))
sys.path.insert(0, str(HERE.parents[1]))

import fakes  # noqa: E402
import sim_bridge  # noqa: E402
from telemetry.bus import TelemetryBus  # noqa: E402
from telemetry.robot_observer import RobotObserver, wait_for_packets  # noqa: E402

SIM_IP = "127.0.0.1"
MIN_SERVO_HZ = 0.9 * sim_bridge.SERVO_RATE_HZ


def angle_diff(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def at_rest(seconds=5.0):
    from xarm.wrapper import XArmAPI

    arm = XArmAPI(SIM_IP)
    bus = TelemetryBus(record=False)
    observer = RobotObserver(bus, SIM_IP).start()
    try:
        assert wait_for_packets(observer, 5, timeout=5), "no report packets from the simulator"
        start = [r.packets for r in observer.readers]
        t0 = time.perf_counter()
        time.sleep(seconds)
        dt = time.perf_counter() - t0
        rates = [(b - a) / dt for a, b in zip(start, [r.packets for r in observer.readers])]
        diffs = []
        for _ in range(10):
            code, pose = arm.get_position()
            tcp = bus.snapshot_state()["robot_tcp"]
            diffs.append((max(abs(pose[i] - tcp[i]) for i in range(3)),
                          max(angle_diff(pose[i], tcp[i]) for i in range(3, 6))))
            time.sleep(0.05)
        sdk_rich = observer.summary()
    finally:
        observer.stop()
        arm.disconnect()
    mm = max(d[0] for d in diffs)
    deg = max(d[1] for d in diffs)
    return {
        "fast_hz": rates[0], "rich_hz": rates[1], "pose_max_mm": mm, "pose_max_deg": deg,
        "firmware": sdk_rich["firmware"],
        "pass_fast": 90.0 <= rates[0] <= 110.0, "pass_rich": 4.0 <= rates[1] <= 6.0,
        "pass_pose": mm <= 0.1 and deg <= 0.1,
    }


class PacedCapture(fakes.FakeCapture):
    def __init__(self, frames):
        super().__init__(frames=frames)
        self.next = None

    def read(self):
        now = time.perf_counter()
        self.next = now if self.next is None else self.next + 1.0 / fakes.FPS
        if self.next > now:
            time.sleep(self.next - now)
        return super().read()


class LoopingHolistic(fakes.FakeHolistic):
    def process(self, image):
        result = fakes.scenario(self.frame % 120)
        self.frame += 1
        return result


def bridge_session(seconds, out):
    frames = int(seconds * fakes.FPS)
    keys = iter([-1] * (frames - 1) + [ord("q")])
    cv2 = sim_bridge.cv2
    cv2.VideoCapture = lambda *a, **k: PacedCapture(frames)
    cv2.imshow = lambda *a: None
    cv2.waitKey = lambda *_a: next(keys)
    cv2.destroyAllWindows = lambda: None
    sim_bridge.mp_holistic.Holistic = LoopingHolistic
    args = sim_bridge.parse_args(["--ip", SIM_IP, "--dual-hand", "--record", "--sessions-dir",
                                  str(out), "--tag", "gate2-sim", "--operator", "fake-operator"])
    before = set(Path(out).iterdir()) if Path(out).exists() else set()
    sim_bridge.run(args)
    (session,) = set(Path(out).iterdir()) - before
    return session


def rows(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def rate(stamps_ns):
    if len(stamps_ns) < 2:
        return 0.0
    return (len(stamps_ns) - 1) / ((stamps_ns[-1] - stamps_ns[0]) / 1e9)


def inspect(session):
    expected = ["session.json", "frames.csv", "servo.csv", "robot_fast.csv", "robot_rich.csv",
                "events.csv"]
    present = {name: (session / name).exists() for name in expected}
    meta = json.loads((session / "session.json").read_text(encoding="utf-8"))
    fast = rows(session / "robot_fast.csv")
    rich = rows(session / "robot_rich.csv")
    servo = rows(session / "servo.csv")
    events = rows(session / "events.csv")
    fast_ns = [int(r["t_recv_ns"]) for r in fast]
    servo_ns = [int(r["t_send_start_ns"]) for r in servo]
    moved = {c: (len({r[c] for r in fast}) > 1) for c in ("j1", "j2", "tcp_x", "tau1", "cmd_cache")}
    rich_moved = {c: (len({r[c] for r in rich}) > 1) for c in ("temp_j1", "current_j1", "voltage_j1",
                                                              "planned_tcp_speed", "cmd_counter")}
    intervals = [(b - a) / 1e6 for a, b in zip(servo_ns, servo_ns[1:])]
    drop_events = [e for e in events if e["kind"] == "drops"]
    return {
        "session": str(session), "files": present, "rows": meta.get("rows"),
        "drops": meta.get("drops"), "drop_events": len(drop_events),
        "robot": meta.get("robot"),
        "fast_hz_csv": rate(fast_ns), "rich_hz_csv": rate([int(r["t_recv_ns"]) for r in rich]),
        "servo_hz_csv": rate(servo_ns),
        "servo_interval_ms": {"mean": statistics.fmean(intervals), "sd": statistics.pstdev(intervals)}
        if intervals else None,
        "fields_that_moved_fast": moved, "fields_that_moved_rich": rich_moved,
        "event_kinds": sorted({e["kind"] for e in events}),
        "halted_events": sum(e["kind"] == "halted" for e in events),
        "pass_files": all(present.values()),
        # Telemetry observes only: the servo loop must keep its rate and never halt in the simulator.
        "pass_servo": rate(servo_ns) >= MIN_SERVO_HZ and not any(e["kind"] == "halted" for e in events),
        "pass_drops": sum((meta.get("drops") or {}).values()) == 0 or bool(drop_events),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--out", default="sessions")
    args = parser.parse_args()
    result = {"at_rest": at_rest()}
    session = bridge_session(args.seconds, args.out)
    result["session"] = inspect(session)
    checks = [result["at_rest"][k] for k in ("pass_fast", "pass_rich", "pass_pose")]
    checks += [result["session"][k] for k in ("pass_files", "pass_drops", "pass_servo")]
    result["pass"] = all(checks)
    print(json.dumps(result, indent=2))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())

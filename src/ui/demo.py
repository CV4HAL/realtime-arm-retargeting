"""Synthetic state for the operator shell: docs snapshots and tests, no camera or robot needed.

    .venv\\Scripts\\python scripts\\render_ui_snapshots.py      (writes docs/img/shell_*.png)
"""
import json
import math
from types import SimpleNamespace

import cv2
import numpy as np

from telemetry.bus import TelemetryBus
from telemetry.clock import now_ns
from telemetry.records import EventRecord, FrameRecord, RobotFastRecord, RobotRichRecord, ServoTickRecord
from ui.console import ConsoleTee
from ui.shell import OperatorShell, live_values

CENTER = np.array([250.0, 0.0, 200.0])


class _Sink:
    def write(self, data):
        return len(data)

    def flush(self):
        pass


def camera_image(w=640, h=480, tracking=True):
    """A plain synthetic frame with the v1 arm drawing on it (already mirrored)."""
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (58, 52, 48)
    yy = np.linspace(0, 1, h)[:, None]
    img[:, :, 0] = (60 + 30 * yy).astype(np.uint8)
    cv2.putText(img, "synthetic frame", (16, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 140, 140), 1,
                cv2.LINE_AA)
    if tracking:
        pts = [(int(w * .56), int(h * .34)), (int(w * .64), int(h * .56)), (int(w * .52), int(h * .70))]
        for a, b in zip(pts, pts[1:]):
            cv2.line(img, a, b, (120, 230, 120), 3, cv2.LINE_AA)
        for p in pts:
            cv2.circle(img, p, 6, (120, 230, 120), -1, cv2.LINE_AA)
        cv2.putText(img, "R", (pts[2][0] - 20, pts[2][1] + 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (0, 255, 255), 2, cv2.LINE_AA)
    return img


def fill_bus(bus, seconds=6.0, halted=False, error=0):
    t_end = now_ns()
    t0 = t_end - int(seconds * 1e9)
    n_frames = int(seconds * 24)
    for i in range(n_frames):
        t = t0 + int(i * 1e9 / 24 + (i % 7) * 1.5e6)
        phase = i / 24.0
        cmd = CENTER + np.array([60 * math.sin(phase), 80 * math.sin(0.7 * phase), 40 * math.cos(phase)])
        bus.put(FrameRecord(frame_idx=i, t_grab_start_ns=t, t_grab_end_ns=t + int(1.8e6),
                            t_pose_end_ns=t + int(29e6), t_map_end_ns=t + int(29.1e6),
                            t_goal_set_ns=t + int(29.2e6), t_render_end_ns=t + int(31e6), tracking=True,
                            vis_shoulder=0.98, vis_elbow=0.93, vis_wrist=0.88, commanded=cmd.tolist()))
    servo_until = t_end - (int(2.5e9) if halted else 0)
    k = 0
    t = t0
    while t < servo_until:
        phase = (t - t0) / 1e9
        cmd = CENTER + np.array([60 * math.sin(phase), 80 * math.sin(0.7 * phase), 40 * math.cos(phase)])
        bus.put(ServoTickRecord(tick_idx=k, t_scheduled_ns=t, t_send_start_ns=t + int(0.3e6),
                                t_send_end_ns=t + int(5e6), goal=cmd.tolist(), cmd=[*cmd, 180.0, 0.0, 0.0],
                                ret_code=0, error_code=0, warn_code=0, status="SERVO"))
        k += 1
        t += int(1e9 / 30 + ((k * 7919) % 11 - 5) * 0.08e6)
    for i in range(int(seconds * 100)):
        tt = t0 + int(i * 1e7)
        phase = (tt - t0) / 1e9 - 0.04
        rep = CENTER + np.array([60 * math.sin(phase), 80 * math.sin(0.7 * phase), 40 * math.cos(phase)])
        if halted and tt > servo_until:
            phase = (servo_until - t0) / 1e9
            rep = CENTER + np.array([60 * math.sin(phase), 80 * math.sin(0.7 * phase), 40 * math.cos(phase)])
        joints = [20 * math.sin(phase + j) for j in range(6)]
        bus.put(RobotFastRecord(t_recv_ns=tt, backend="raw_socket", motion_state=4 if halted else 1,
                                mode=1, cmd_cache=1, joints=joints, tcp=[*rep, 180.0, 0.0, 0.0]))
    for i in range(int(seconds * 5)):
        bus.put(RobotRichRecord(t_recv_ns=t0 + int(i * 2e8), error_code=error, warn_code=0,
                                is_simulation=True))
    bus.update_state(robot_tcp=[*rep, 180.0, 0.0, 0.0], robot_state=4 if halted else 1, robot_mode=1,
                     robot_cmd_cache=1, robot_firmware="v2.4.0", robot_is_simulation=True,
                     robot_temps=[0] * 6, robot_error=error, robot_warn=0,
                     robot_error_label="C31 Collision Caused Abnormal Current" if error == 31 else None)
    for t, kind, detail in ((t0 + int(3e8), "observer", {"port": 30003, "status": "connected", "reconnects": 0}),
                            (t0 + int(3e8), "observer", {"port": 30002, "status": "connected", "reconnects": 0}),
                            (t0 + int(9e8), "state_change", {"source": "bridge", "previous": "HOMING", "value": "SERVO"}),
                            (t0 + int(2.1e9), "gripper_cmd", {"closed": True, "ret_code": 0}),
                            (t0 + int(3.0e9), "gripper_cmd", {"closed": False, "ret_code": 0})):
        bus.put(EventRecord(t, kind, json.dumps(detail, sort_keys=True)))
    if halted:
        bus.put(EventRecord(servo_until, "halted", json.dumps({"error_code": error, "halt_id": 1, "ret_code": 1})))


def demo(state="ok", view="OPERATE", dual_hand=True):
    """(shell, image, live) for one of 'ok', 'lost', 'halted'."""
    bus = TelemetryBus(record=False)
    halted = state == "halted"
    fill_bus(bus, halted=halted, error=31 if halted else 0)
    console = ConsoleTee(_Sink())
    console.write("[telemetry] session not recorded (no --record)\n")
    if halted:
        console.write("[safety] HALTED 1/31 - press E then Y\n")
    robot = SimpleNamespace(status="HALTED 1/31 - press E then Y" if halted else "SERVO", halted=halted,
                            halt_id=1 if halted else 0, ip="127.0.0.1", arm=object())
    observer = SimpleNamespace(backend="raw_socket", readers=[
        SimpleNamespace(port=30003, packets=6012, reconnects=0, truncated=0),
        SimpleNamespace(port=30002, packets=301, reconnects=0, truncated=0)])
    telemetry = SimpleNamespace(session=None, writer=None, observer=observer)
    shell = OperatorShell(bus, robot=robot, telemetry=telemetry,
                          source_info={"kind": "camera", "source": "0", "width": 640, "height": 480},
                          ip="127.0.0.1", dual_hand=dual_hand, console=console)
    shell.view = view
    tracking = state != "lost"
    live = live_values(fps=21.4, tracking=tracking, vis=(0.98, 0.93, 0.88) if tracking else (0.31, 0.12, 0.05),
                       commanded=CENTER + [40.0, -25.0, 10.0], target=CENTER + [40.0, -25.0, 10.0],
                       grip=0.4, gesture="middle" if state == "ok" else None,
                       lock_axis="Z" if state == "ok" else None, gripper_closed=False,
                       orientation=[12.0, -4.0, 41.0] if dual_hand else None, clutch=False)
    return shell, camera_image(tracking=tracking), live

"""Test doubles: a fake xArm, simulated clocks, a fake camera, a scripted MediaPipe Holistic and a
recording robot link. Test-only. The landmark lists are real MediaPipe protobufs, so the drawing
helpers in sim_bridge.py work on them exactly as they do on live tracking results."""
from types import SimpleNamespace

import numpy as np
from mediapipe.framework.formats import landmark_pb2

WIDTH, HEIGHT = 640, 480
FPS = 30.0

RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST = 12, 14, 16


class FakeClock:
    """Replaces the `time` module inside sim_bridge: every perf_counter() call advances 1/30 s."""

    def __init__(self, step=1.0 / FPS):
        self.now = 1000.0
        self.step = step

    def perf_counter(self):
        self.now += self.step
        return self.now

    def sleep(self, seconds):
        self.now += max(0.0, seconds)

    def time(self):
        return self.now


class FakeCapture:
    """cv2.VideoCapture stand-in that yields synthetic frames."""

    def __init__(self, source=0, frames=120):
        self.source = source
        self.frames = frames
        self.index = 0
        self.released = False

    def isOpened(self):
        return True

    def read(self):
        if self.index >= self.frames:
            return False, None
        frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        frame[:, :, 0] = np.linspace(0, 120, WIDTH, dtype=np.uint8)[None, :]
        frame[:, :, 1] = (self.index * 2) % 255
        frame[:, :, 2] = np.linspace(40, 160, HEIGHT, dtype=np.uint8)[:, None]
        self.index += 1
        return True, frame

    def get(self, prop):
        import cv2

        if prop == cv2.CAP_PROP_FPS:
            return FPS
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return float(self.frames)
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return float(WIDTH)
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(HEIGHT)
        return 0.0

    def set(self, prop, value):
        return True

    def release(self):
        self.released = True


# ---------------------------------------------------------------------------------------------
# Landmark scenario
# ---------------------------------------------------------------------------------------------

def _normalized(points_px, z=None):
    out = landmark_pb2.NormalizedLandmarkList()
    for i, (x, y) in enumerate(points_px):
        lm = out.landmark.add()
        lm.x = float(x) / WIDTH
        lm.y = float(y) / HEIGHT
        lm.z = float(z[i]) if z is not None else 0.0
    return out


def make_hand(open_hand=True, pinch=None, angle_deg=0.0, tilt=0.0, center=(320.0, 260.0)):
    """21 hand landmarks. `pinch` is None, 'index', 'middle' or 'ring'."""
    points = np.zeros((21, 2))
    z = np.zeros(21)
    points[0] = [0, 0]                       # wrist
    points[5] = [-30, -95]                   # index MCP
    points[9] = [0, -100]                    # middle MCP
    points[13] = [18, -95]
    points[17] = [32, -85]                   # pinky MCP
    length = 200 if open_hand else 95
    for tip, dx in ((8, -32), (12, 0), (16, 24), (20, 44)):
        points[tip] = [dx, -length]
        points[tip - 1] = [dx, -length * 0.8]
        points[tip - 2] = [dx, -length * 0.65]
    points[1:5] = [[-20, -20], [-40, -35], [-55, -50], [-62, -62]]  # thumb, tip = 4
    if pinch is not None:
        tip = {"index": 8, "middle": 12, "ring": 16}[pinch]
        points[tip] = points[4] + [6, 0]
    z[17] = tilt
    z[5] = -tilt
    z[9] = tilt * 0.5
    c, s = np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))
    points = points @ np.array([[c, -s], [s, c]]).T + np.asarray(center)
    return _normalized(points, z / WIDTH)


def make_pose(phase, visible=True):
    """Image and world pose landmarks with the right arm reaching to `phase` in [-1, 1]."""
    image = landmark_pb2.NormalizedLandmarkList()
    world = landmark_pb2.LandmarkList()
    shoulder = np.array([-0.18, -0.45, 0.0])
    elbow = shoulder + np.array([-0.05 + 0.08 * phase, 0.25, -0.10 - 0.05 * phase])
    wrist = elbow + np.array([0.02 + 0.12 * phase, -0.05 + 0.10 * np.sin(np.pi * phase),
                              -0.20 - 0.10 * phase])
    for i in range(33):
        lm_img = image.landmark.add()
        lm_w = world.landmark.add()
        p = {RIGHT_SHOULDER: shoulder, RIGHT_ELBOW: elbow, RIGHT_WRIST: wrist}.get(i)
        if p is None:
            p = np.array([0.0, 0.0, 0.0])
        lm_w.x, lm_w.y, lm_w.z = (float(v) for v in p)
        lm_img.x = float(0.5 + p[0] * 0.8)
        lm_img.y = float(0.5 + p[1] * 0.8)
        lm_img.z = float(p[2])
        vis = 0.95 if visible else 0.1
        lm_img.visibility = vis
        lm_w.visibility = vis
    return image, world


def scenario(frame):
    """Holistic result for frame index `frame` of the scripted 120-frame session.

    0-29 arm sweep, open right hand · 30-44 index pinch (gripper) · 45-59 middle pinch (Z lock)
    60-74 left hand rotating · 75-89 left fist (clutch) · 90-99 tracking lost · 100-104 ring pinch
    105-119 arm sweep with no right hand.
    """
    phase = float(np.sin(frame / 12.0))
    visible = not (90 <= frame < 100)
    pose, world = make_pose(phase, visible)
    right = None
    if frame < 105:
        pinch = None
        if 30 <= frame < 45:
            pinch = "index"
        elif 45 <= frame < 60:
            pinch = "middle"
        elif 100 <= frame < 105:
            pinch = "ring"
        right = make_hand(True, pinch, angle_deg=5.0, center=(420.0, 250.0))
    left = None
    if 60 <= frame < 90:
        fist = frame >= 75
        left = make_hand(not fist, None, angle_deg=(frame - 60) * 3.0,
                         tilt=(frame - 60) * 2.0, center=(200.0, 260.0))
    return SimpleNamespace(
        pose_landmarks=pose if frame != 95 else None,
        pose_world_landmarks=world if frame != 95 else None,
        # MediaPipe labels hands by the person's anatomy on the unmirrored image.
        left_hand_landmarks=left,
        right_hand_landmarks=right,
        face_landmarks=None,
    )


class FakeHolistic:
    """mp.solutions.holistic.Holistic stand-in driven by `scenario`."""

    def __init__(self, *args, **kwargs):
        self.frame = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def close(self):
        pass

    def process(self, image):
        result = scenario(self.frame)
        self.frame += 1
        return result


# ---------------------------------------------------------------------------------------------
# Robot side
# ---------------------------------------------------------------------------------------------

class FakeRobotLink:
    """Records what run() asks of the robot link."""

    instances = []

    def __init__(self, *args, **kwargs):
        self.args = args
        self.calls = []
        self.keys = []
        self.status = "SERVO"
        FakeRobotLink.instances.append(self)

    def connect(self):
        self.calls.append(("connect",))

    def set_gripper(self, closed):
        self.calls.append(("set_gripper", bool(closed)))

    def set_goal(self, target, orientation_offset=None):
        orient = None if orientation_offset is None else [float(v) for v in orientation_offset]
        self.calls.append(("set_goal", [float(v) for v in target], orient))

    def request_reenable(self, key=None):
        """Called every frame by run(); not part of the recorded robot commands."""
        self.keys.append(key)

    def shutdown(self):
        self.calls.append(("shutdown",))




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

    def move_gohome(self, **kwargs):
        self.pose = [207.0, 0.0, 112.0, 180.0, 0.0, 0.0]
        return self._call("move_gohome", **kwargs)

    def set_position(self, *args, **kwargs):
        self.pose = [float(v) for v in args[:6]]
        return self._call("set_position", *[float(v) for v in args], **kwargs)

    def disconnect(self):
        self.connected = False
        return self._call("disconnect")


# Attributes and methods of XArmAPI that only read; used by the read-only proxy in the telemetry
# tests (everything else from telemetry code is treated as a write).
FakeArm.READ_ONLY = {
    "connected", "error_code", "warn_code", "state", "mode", "angles", "position",
    "joints_torque", "temperatures", "currents", "voltages", "cmd_num", "realtime_tcp_speed",
    "realtime_joint_speeds", "default_is_radian", "is_simulation_robot", "register_report_callback",
    "release_report_callback",
}

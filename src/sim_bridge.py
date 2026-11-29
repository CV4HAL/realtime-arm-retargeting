import argparse
import sys
import threading
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from holistic_tracking import grip_value, hand_openness, scaled_points
from pinch import AXIS_NAMES, GESTURE_AXIS, PINCH_FINGERS, AxisLock, PinchDetector
from sources import FrameSource
from telemetry.clock import now_ns, seconds_to_ns
from telemetry.records import FrameRecord, ServoTickRecord

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles
PoseLandmark = mp_holistic.PoseLandmark

BOX_CENTER_MM = np.array([250.0, 0.0, 200.0])
BOX_HALF_SIZE_MM = np.array([100.0, 150.0, 100.0])
HOME_SPEED_DEG_S = 30
MOVE_SPEED_MM_S = 100

FORWARD_NEUTRAL = 0.45
FORWARD_RANGE = 0.35

EMA_ALPHA = 0.3
MAX_STEP_MM = 8.0
MAX_ANGLE_STEP_DEG = 2.0
SERVO_RATE_HZ = 30
MIN_VISIBILITY = 0.5
# Re-enabling after an error takes two different keys, E then Y within REENABLE_CONFIRM_S: one
# key held down (auto-repeat) can never produce both. E only counts once this halt has been on
# screen for REENABLE_SHOWN_S over more than REENABLE_SHOWN_FRAMES rendered frames, so a key
# queued while the window was frozen, or pressed before the fault, does not count.
REENABLE_CONFIRM_S = 3.0
REENABLE_SHOWN_S = 0.5
REENABLE_SHOWN_FRAMES = 3

HAND_ANGLE_RANGE_DEG = np.array([60.0, 45.0, 60.0])
ORIENTATION_RANGE_DEG = np.array([30.0, 30.0, 45.0])
ORIENTATION_DEADZONE_DEG = 8.0
FIST_ON_THRESHOLD = 1.15
FIST_OFF_THRESHOLD = 1.4

PINCH_IDLE_COLOR = (255, 200, 80)
PINCH_ACTIVE_COLOR = (0, 140, 255)
PINCH_LINE_IDLE_COLOR = (150, 150, 150)
PINCH_TIP_RADIUS_PX = 9
PINCH_LINE_THICKNESS_PX = 3

WINDOW_NAME = "CV4HAL - Sim Bridge (press q to quit)"
SESSIONS_DIR = Path(__file__).resolve().parents[1] / "sessions"


def arm_to_offset(world_landmarks):
    lm = world_landmarks.landmark
    shoulder = lm[PoseLandmark.RIGHT_SHOULDER.value]
    elbow = lm[PoseLandmark.RIGHT_ELBOW.value]
    wrist = lm[PoseLandmark.RIGHT_WRIST.value]

    p_shoulder = np.array([shoulder.x, shoulder.y, shoulder.z])
    p_elbow = np.array([elbow.x, elbow.y, elbow.z])
    p_wrist = np.array([wrist.x, wrist.y, wrist.z])

    arm_length = np.linalg.norm(p_elbow - p_shoulder) + np.linalg.norm(p_wrist - p_elbow)
    if arm_length < 1e-6:
        return None

    dx, dy, dz = (p_wrist - p_shoulder) / arm_length
    forward = (-dz - FORWARD_NEUTRAL) / FORWARD_RANGE
    offset = np.array([forward, dx, -dy])
    return np.clip(offset, -1.0, 1.0)


def arm_visible(pose_landmarks):
    lm = pose_landmarks.landmark
    joints = (PoseLandmark.RIGHT_SHOULDER, PoseLandmark.RIGHT_ELBOW, PoseLandmark.RIGHT_WRIST)
    return all(lm[j.value].visibility >= MIN_VISIBILITY for j in joints)


def offset_to_target(offset):
    return BOX_CENTER_MM + offset * BOX_HALF_SIZE_MM


def hand_to_angles(hand_landmarks, width, height):
    wrist, index_mcp, middle_mcp, pinky_mcp = scaled_points(
        hand_landmarks, (0, 5, 9, 17), width, height)

    forward = middle_mcp - wrist
    normal = np.cross(index_mcp - wrist, pinky_mcp - wrist)
    forward_norm = np.linalg.norm(forward)
    normal_norm = np.linalg.norm(normal)
    if forward_norm < 1e-6 or normal_norm < 1e-6:
        return None
    forward /= forward_norm
    normal /= normal_norm

    roll = np.degrees(np.arctan2(normal[0], normal[2]))
    pitch = np.degrees(np.arcsin(np.clip(forward[2], -1.0, 1.0)))
    yaw = np.degrees(np.arctan2(forward[0], -forward[1]))
    return np.array([roll, pitch, yaw])


def angles_to_offset(angles):
    shrunk = np.sign(angles) * np.maximum(np.abs(angles) - ORIENTATION_DEADZONE_DEG, 0.0)
    span = HAND_ANGLE_RANGE_DEG - ORIENTATION_DEADZONE_DEG
    return np.clip(shrunk / span, -1.0, 1.0) * ORIENTATION_RANGE_DEG


class Clutch:
    def __init__(self):
        self.engaged = False

    def update(self, openness):
        if self.engaged and openness > FIST_OFF_THRESHOLD:
            self.engaged = False
        elif not self.engaged and openness < FIST_ON_THRESHOLD:
            self.engaged = True
        return self.engaged


class TargetFilter:
    def __init__(self, initial, alpha=EMA_ALPHA):
        self.value = np.array(initial, dtype=float)
        self.alpha = alpha

    def update(self, raw):
        self.value = self.alpha * np.asarray(raw) + (1.0 - self.alpha) * self.value
        return self.value.copy()


def limit_step(current, desired, max_step=MAX_STEP_MM):
    delta = desired - current
    distance = np.linalg.norm(delta)
    if distance <= max_step:
        return desired.copy()
    return current + delta * (max_step / distance)


def wrap_angle(angles):
    return np.where(np.abs(angles) > 180.0, angles - 360.0 * np.sign(angles), angles)


class RobotLink:
    def __init__(self, ip, rate_hz, telemetry=None, observer_backend="raw_socket", arm_factory=None):
        # TELEMETRY: `telemetry` only observes. Every hook below takes timestamps or reads state;
        # the values, order and rate of the commands sent to the arm are unchanged.
        self.telemetry = telemetry
        self.observer_backend = observer_backend
        self.arm_factory = arm_factory  # --sim: builds a SimArm instead of an XArmAPI
        self.tick_idx = 0
        self.ip = ip
        self.period = 1.0 / rate_hz
        self.arm = None
        self.orientation = None
        self.command = BOX_CENTER_MM.copy()
        self.goal = BOX_CENTER_MM.copy()
        self.orientation_command = np.zeros(3)
        self.orientation_goal = np.zeros(3)
        self.status = "OFFLINE"
        self.gripper_closed = False
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = None
        # SAFETY: after any error the link is HALTED until the operator presses E then Y.
        # The servo thread owns `halted`, `halt_id` and `status`; the vision thread only records
        # what it saw (shown_*) and what was pressed (armed_*, reenable_*).
        self.halted = False
        self.halt_id = 0
        self.halt_reason = ""
        self.halt_note = ""
        self.reenable_event = threading.Event()
        self.reenable_halt_id = -1
        self.shown_halt_id = -1
        self.shown_since = 0.0
        self.shown_frames = 0
        self.armed_halt_id = -1
        self.armed_at = 0.0
        self.failed_attempts = 0  # bumped by the servo thread after each failed re-enable
        self.last_ignored = None

    def connect(self):
        from xarm.wrapper import XArmAPI

        self._set_status("CONNECTING")
        # SIM-TO-REAL: no change needed, self.ip comes from --ip. On the real arm this opens a
        # connection to the physical controller, so check the IP twice before running.
        self.arm = self.arm_factory() if self.arm_factory is not None else XArmAPI(self.ip)
        if not self.arm.connected:
            raise ConnectionError(f"Could not connect to the robot at {self.ip}")
        if self.telemetry is not None:
            self._attach_observer()
        self.prepare()
        self.go_home()
        self.start_servo()

    def _attach_observer(self):
        from telemetry.robot_observer import RobotObserver

        tel = self.telemetry
        if tel.session is not None:
            tel.session.update(robot_ip=self.ip)
        tel.attach_observer(RobotObserver(tel.bus, self.ip, self.observer_backend, arm=self.arm))

    def _set_status(self, status):
        if status != self.status and self.telemetry is not None:
            self._tel(lambda bus: (bus.event("state_change", source="bridge", value=status,
                                             previous=self.status),
                                   bus.update_state(bridge_status=status)))
        self.status = status

    def _tel(self, hook):
        """Run a telemetry hook. TELEMETRY: a failing hook must never stop the servo thread or
        change control: it is reported once and telemetry is switched off for this link."""
        tel = self.telemetry
        if tel is None:
            return
        try:
            hook(tel.bus)
        except Exception as exc:
            self.telemetry = None
            print(f"[telemetry] hook failed, robot telemetry off: {exc!r}", flush=True)

    def prepare(self):
        # SIM-TO-REAL: on the real arm, enable motors only after the safety checklist in
        # docs/SIM_TO_REAL.md (e-stop in reach, workspace clear). motion_enable(True) below releases the brakes.
        # SIM-TO-REAL: add reduced mode / TCP speed and boundary here (set_reduced_mode,
        # set_reduced_max_tcp_speed, set_reduced_tcp_boundary) before the first real run.
        # How to pick the values: docs/SIM_TO_REAL.md, section 3.
        self.arm.clean_error()
        self.arm.clean_warn()
        self.arm.motion_enable(enable=True)
        self.arm.set_mode(0)
        self.arm.set_state(0)

    def go_home(self):
        self._set_status("HOMING")
        # SIM-TO-REAL: this moves the real arm immediately after connecting. Lower HOME_SPEED_DEG_S
        # for the first real run and make sure the path to the home pose is clear.
        self.arm.move_gohome(speed=HOME_SPEED_DEG_S, wait=True)
        _, pose = self.arm.get_position()
        self.orientation = list(pose[3:6])
        self.arm.set_position(*BOX_CENTER_MM, *self.orientation,
                              speed=MOVE_SPEED_MM_S, wait=True)

    def start_servo(self):
        # SIM-TO-REAL: servo mode streams targets straight to the controller with no trajectory planning.
        # Keep MAX_STEP_MM / MAX_ANGLE_STEP_DEG low for the first real run (see docs/SIM_TO_REAL.md).
        self.arm.set_mode(1)
        self.arm.set_state(0)
        self._set_status("SERVO")
        self.thread = threading.Thread(target=self.servo_loop, daemon=True)
        self.thread.start()

    def set_goal(self, target, orientation_offset=None):
        with self.lock:
            self.goal = np.asarray(target, dtype=float)
            if orientation_offset is not None:
                self.orientation_goal = np.asarray(orientation_offset, dtype=float)

    def set_gripper(self, closed):
        if closed == self.gripper_closed:
            return
        self.gripper_closed = closed
        if self.arm is None:
            return
        t_start = now_ns()
        if closed:
            code = self.arm.close_lite6_gripper(sync=False)
        else:
            code = self.arm.open_lite6_gripper(sync=False)
        t_return = now_ns()
        self._tel(lambda bus: bus.event("gripper_cmd", t_ns=t_start, closed=closed,
                                        t_return_ns=t_return, ret_code=code))

    def servo_loop(self):
        try:
            self._servo_loop()
        except Exception as exc:
            # A crash here must not look like a healthy SERVO or a recoverable HALTED.
            self.halted = True
            self._set_status("SERVO THREAD STOPPED - quit and restart")
            print(f"[safety] servo thread stopped: {exc!r}", flush=True)
            raise

    def _halt_view(self):
        """What the operator is looking at: this halt, after this many failed re-enables. A press
        only counts for the view it was made on, once that view has been on screen."""
        return (self.halt_id, self.failed_attempts)

    def _halted_status(self):
        if self.armed_halt_id == self._halt_view() and time.perf_counter() - self.armed_at <= REENABLE_CONFIRM_S:
            return f"HALTED {self.halt_reason} - press Y to confirm"
        prefix = f"HALTED {self.halt_note}" if self.halt_note else f"HALTED {self.halt_reason}"
        return f"{prefix} - press E then Y"

    def _servo_loop(self):
        next_tick = time.perf_counter()
        while not self.stop_event.is_set():
            # Re-enabling runs here, in the servo thread, so the arm is never driven from two threads.
            if self.reenable_event.is_set():
                # Only a confirmation made for this very halt counts (Bug 2): a request left over
                # from an earlier halt is ignored.
                ok = False
                if self.halted and self.reenable_halt_id == self.halt_id and not self.stop_event.is_set():
                    self._set_status("HALTED - re-enabling...")
                    ok = self.recover()
                    if not ok:
                        # The failure must be on screen before another E then Y can count.
                        self.failed_attempts += 1
                # Cleared only now: keys pressed while the attempt ran were ignored, so a second
                # E then Y cannot start another attempt the moment this one fails.
                self.reenable_event.clear()
                if ok:
                    self.halted = False
                    self.halt_note = ""
                    self._tel(lambda bus: bus.event(
                        "reenable", ok=True, halt_id=self.halt_id,
                        resync_xyz=self.command.tolist(),
                        resync_orientation_offset=np.asarray(self.orientation_command).tolist()))
                    self._set_status("SERVO")
                    # Restart the schedule: re-enabling took time, and catching up would send
                    # several commands back-to-back, faster than one step per period. Go back to
                    # the top so a shutdown that started meanwhile is seen before any command.
                    next_tick = time.perf_counter()
                    continue
            if self.halted:
                # SAFETY: while halted nothing is sent and the command does not drift towards the
                # operator's goal, so re-enabling cannot start with a jump (Bug 2b).
                self._set_status(self._halted_status())
                next_tick += self.period
                time.sleep(max(0.0, next_tick - time.perf_counter()))
                continue
            with self.lock:
                goal = self.goal.copy()
                orientation_goal = self.orientation_goal.copy()
            self.command = limit_step(self.command, goal)
            self.orientation_command = limit_step(self.orientation_command, orientation_goal,
                                                  MAX_ANGLE_STEP_DEG)
            angles = wrap_angle(np.asarray(self.orientation) + self.orientation_command)
            if self.stop_event.is_set():
                break  # shutdown started: never send after it
            tel = self.telemetry
            t_send_start = now_ns() if tel is not None else None
            # SIM-TO-REAL: this is the call that moves the real arm (30 Hz by default). The workspace
            # limit is only the software box (BOX_CENTER_MM +/- BOX_HALF_SIZE_MM); there is no controller-side limit yet.
            code = self.arm.set_servo_cartesian([*self.command, *angles], is_radian=False)
            t_send_end = now_ns() if tel is not None else None
            error_code = self.arm.error_code  # read once: the halt, the reason and the logs agree
            if code != 0 or error_code != 0:
                # SAFETY: no automatic recovery. Stay halted until the operator presses E then Y.
                self.halt_id += 1
                self.halt_reason = f"{code}/{error_code}"
                self.halt_note = ""
                self.halted = True
                self.reenable_event.clear()
                self._set_status(self._halted_status())
                print(f"[safety] {self.status}", flush=True)
                halt_id = self.halt_id
                self._tel(lambda bus: bus.event("halted", halt_id=halt_id, ret_code=code,
                                                error_code=error_code))
            else:
                self._set_status("SERVO")
            if tel is not None:
                warn_code = getattr(self.arm, "warn_code", None)
                record = dict(tick_idx=self.tick_idx, t_scheduled_ns=seconds_to_ns(next_tick),
                              t_send_start_ns=t_send_start, t_send_end_ns=t_send_end,
                              goal=goal.tolist(),
                              cmd=[*self.command.tolist(), *np.asarray(angles).tolist()],
                              ret_code=code, error_code=error_code, warn_code=warn_code,
                              status=self.status)
                self._tel(lambda bus: bus.put(ServoTickRecord(**record)))
            self.tick_idx += 1
            next_tick += self.period
            time.sleep(max(0.0, next_tick - time.perf_counter()))

    def request_reenable(self, key=None):
        """Called from the vision thread on every rendered frame with the key read on it (masked
        waitKey code, or None/-1 for no key). Never touches the arm.

        E arms a re-enable once the current halt has been on screen long enough; Y within
        REENABLE_CONFIRM_S confirms it and records a request for the servo thread.
        """
        now = time.perf_counter()
        if not self.halted:
            self.shown_halt_id = -1
            self.armed_halt_id = -1
            return
        if self.reenable_event.is_set():
            return  # a re-enable is requested or running: no key counts until it has finished
        view = self._halt_view()
        if self.shown_halt_id != view:
            # First frame drawn for this halt (or this failure): count from here, forget presses.
            self.shown_halt_id = view
            self.shown_since = now
            self.shown_frames = 0
            self.armed_halt_id = -1
        self.shown_frames += 1
        shown = self.shown_frames > REENABLE_SHOWN_FRAMES and now - self.shown_since >= REENABLE_SHOWN_S
        if key in (ord("e"), ord("E")):
            if shown:
                self.armed_halt_id = view
                self.armed_at = now
                self.last_ignored = None
            else:
                self._ignored(key, view, "E ignored: wait until HALTED has been on screen, then press E")
        elif key in (ord("y"), ord("Y")):
            if self.armed_halt_id == view and now - self.armed_at <= REENABLE_CONFIRM_S:
                self.armed_halt_id = -1
                self.last_ignored = None
                self.reenable_halt_id = view[0]
                self.reenable_event.set()
            else:
                self._ignored(key, view, "Y ignored: press E first, then Y within "
                              f"{REENABLE_CONFIRM_S:.0f} s")

    def _ignored(self, key, view, message):
        # A held key repeats on every frame: say it once, not 30 times a second.
        if self.last_ignored != (key, view):
            self.last_ignored = (key, view)
            print(f"[safety] {message}", flush=True)

    def recover(self):
        """Manual re-enable, run by the servo thread after the operator pressed E then Y.

        Clears the error, re-enables motion and resynchronises the command with the pose the
        controller reports, so limit_step moves the arm from where it really is. Returns True on
        success; on any failure the link stays halted and waits for another E then Y. Stops before
        the next controller call if a shutdown has started.
        """
        print("[safety] re-enable requested", flush=True)
        steps = (lambda: self.arm.clean_error(), lambda: self.arm.clean_warn(),
                 lambda: self.arm.motion_enable(enable=True), lambda: self.arm.set_mode(1),
                 lambda: self.arm.set_state(0))
        codes = []
        for step in steps:
            if self.stop_event.is_set():
                print("[safety] re-enable abandoned: shutting down", flush=True)
                self._tel(lambda bus: bus.event("reenable", ok=False, halt_id=self.halt_id,
                                                reason="abandoned", codes=list(codes)))
                return False
            codes.append(step())
        code, pose = self.arm.get_position()
        # The SDK maps some failures of motion_enable/set_mode/set_state to 0, so success is judged
        # by the arm's state too, read fresh: no error left, not stopped, not paused. Code 2 (a
        # warning) is not fatal.
        self.arm.get_err_warn_code()
        state = getattr(self.arm, "state", 0)
        ok = (all(c in (0, 2) for c in codes) and code == 0 and pose is not None and len(pose) >= 6
              and self.arm.error_code == 0 and state not in (3, 4, 5))
        if not ok:
            self.halt_note = f"re-enable failed ({self.arm.error_code})"
            self._set_status(self._halted_status())
            error_code = self.arm.error_code
            self._tel(lambda bus: bus.event("reenable", ok=False, halt_id=self.halt_id,
                                            reason="not ready", codes=codes, position_code=code,
                                            error_code=error_code, state=state))
            print(f"[safety] {self.status} codes={codes} position={code} state={state}", flush=True)
            return False
        self.command = np.asarray(pose[:3], dtype=float)
        self.orientation_command = wrap_angle(np.asarray(pose[3:6], dtype=float)
                                              - np.asarray(self.orientation, dtype=float))
        print(f"[safety] re-enabled at {np.round(self.command, 1).tolist()} mm", flush=True)
        return True

    def _attempt(self, label, action, errors):
        """Run one shutdown step. Any exception, Ctrl+C included, is logged and kept so the
        remaining steps still run; shutdown() re-raises the first one at the end."""
        try:
            return action()
        except BaseException as exc:
            print(f"[safety] shutdown step '{label}' failed: {exc!r}", flush=True)
            errors.append(exc)
            return None

    def _tool_off(self, when, errors):
        """Turn the gripper/suction outputs off (both tool outputs low)."""
        code = self._attempt(f"tool off {when}", lambda: self.arm.stop_lite6_gripper(sync=False), errors)
        # The controller answers 1 or 2 while it has an uncleared error or warning: the command
        # was still sent. Anything else is a real failure.
        if code not in (None, 0, 1, 2):
            print(f"[safety] stop_lite6_gripper ({when}) returned {code}", flush=True)

    def shutdown(self):
        self.stop_event.set()
        errors = []
        if self.thread is not None:
            self._attempt("wait for servo thread", lambda: self.thread.join(timeout=2.0), errors)
            if self.thread.is_alive():
                print("[safety] WARNING: servo thread still running during shutdown", flush=True)
        if self.arm is None:
            if errors:
                raise errors[0]
            return
        try:
            # SAFETY: turn the gripper/suction off on every exit, before stopping. sync=False runs
            # it immediately, outside the motion queue that set_state(4) clears.
            skip_tool = False
            if getattr(self.arm, "state", None) == 3:
                # The SDK makes tool IO wait, with no timeout, while the arm is paused. Stop
                # first; if it is still paused, skip rather than hang with the suction on.
                self._attempt("stop paused arm", lambda: self.arm.set_state(4), errors)
                skip_tool = getattr(self.arm, "state", None) == 3
            if skip_tool:
                print("[safety] WARNING: arm still paused, tool NOT turned off. Turn it off in "
                      "UFACTORY Studio or press reset.", flush=True)
            else:
                self._tool_off("before stop", errors)
            # SIM-TO-REAL: set_state(4) is the SDK stop state. It is not a replacement for the
            # physical e-stop button, which must stay within reach.
            self._attempt("set_state(4)", lambda: self.arm.set_state(4), errors)
            self._attempt("set_mode(0)", lambda: self.arm.set_mode(0), errors)
            self._attempt("set_state(0)", lambda: self.arm.set_state(0), errors)
            if self.thread is not None and self.thread.is_alive():
                # A re-enable may still have been talking to the controller: wait once more and
                # repeat the stop so its set_mode(1)/set_state(0) cannot be the last word.
                self._attempt("wait for servo thread", lambda: self.thread.join(timeout=2.0), errors)
                self._attempt("set_state(4) again", lambda: self.arm.set_state(4), errors)
                self._attempt("set_mode(0) again", lambda: self.arm.set_mode(0), errors)
                self._attempt("set_state(0) again", lambda: self.arm.set_state(0), errors)
            if skip_tool and getattr(self.arm, "state", None) != 3:
                skip_tool = False  # the stop above took the arm out of pause: the tool IO is safe now
                print("[safety] pause cleared, turning the tool off now", flush=True)
            if not skip_tool:
                # Again once stopped: on firmware older than 2.4.101 sync=False is ignored and the
                # first call may have been queued and then cleared by set_state(4).
                self._tool_off("after stop", errors)
                readback = self._attempt("read tool outputs", self.arm.get_tgpio_output_digital, errors)
                if readback is None or readback[0] not in (0, 1, 2):
                    print("[safety] WARNING: could not read the tool outputs back; check that the "
                          "gripper/suction is off", flush=True)
                elif any(readback[1][:2]):
                    print(f"[safety] WARNING: tool outputs still on after shutdown: {readback[1][:2]}",
                          flush=True)
        finally:
            self._attempt("disconnect", self.arm.disconnect, errors)
            self._set_status("DISCONNECTED")
        if errors:
            raise errors[0]


def operator_hands(results, swap):
    left, right = results.left_hand_landmarks, results.right_hand_landmarks
    return (right, left) if swap else (left, right)

def draw_arm(image, pose_landmarks, tracking):
    height, width = image.shape[:2]
    joints = (PoseLandmark.RIGHT_SHOULDER, PoseLandmark.RIGHT_ELBOW, PoseLandmark.RIGHT_WRIST)
    points = [(int(pose_landmarks.landmark[j.value].x * width),
               int(pose_landmarks.landmark[j.value].y * height)) for j in joints]
    color = (120, 230, 120) if tracking else (80, 180, 255)
    cv2.line(image, points[0], points[1], color, 3, cv2.LINE_AA)
    cv2.line(image, points[1], points[2], color, 3, cv2.LINE_AA)
    for point in points:
        cv2.circle(image, point, 6, color, -1, cv2.LINE_AA)
        
def draw_hand_label(image, hand_landmarks, text):
    height, width = image.shape[:2]
    wrist = hand_landmarks.landmark[0]
    x = width - int(wrist.x * width)
    y = int(wrist.y * height)
    cv2.putText(image, text, (x - 10, y + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2, cv2.LINE_AA)


def draw_pinch(image, hand_landmarks, gesture):
    """Highlight the right-hand fingertips and the thumb-to-finger lines."""
    height, width = image.shape[:2]
    lm = hand_landmarks.landmark
    thumb = (int(lm[4].x * width), int(lm[4].y * height))
    for name, tip_index in PINCH_FINGERS.items():
        tip = (int(lm[tip_index].x * width), int(lm[tip_index].y * height))
        active = name == gesture
        color = PINCH_ACTIVE_COLOR if active else PINCH_IDLE_COLOR
        cv2.line(image, thumb, tip, color if active else PINCH_LINE_IDLE_COLOR,
                 PINCH_LINE_THICKNESS_PX if active else 1, cv2.LINE_AA)
        cv2.circle(image, tip, PINCH_TIP_RADIUS_PX, color, -1 if active else 2, cv2.LINE_AA)
    cv2.circle(image, thumb, PINCH_TIP_RADIUS_PX, PINCH_ACTIVE_COLOR if gesture else PINCH_IDLE_COLOR,
               -1 if gesture else 2, cv2.LINE_AA)


def draw_gesture_status(image, gripper_closed, axis):
    height, width = image.shape[:2]
    lines = (
        (f"GRIPPER {'CLOSED' if gripper_closed else 'OPEN'}",
         PINCH_ACTIVE_COLOR if gripper_closed else (200, 200, 200)),
        (f"AXIS LOCK: {AXIS_NAMES[axis] if axis is not None else 'NONE'}",
         PINCH_ACTIVE_COLOR if axis is not None else (200, 200, 200)),
    )
    for row, (text, color) in enumerate(lines):
        cv2.putText(image, text, (width - 230, height - 40 + row * 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)


def draw_overlay(image, fps, target, grip, tracking, robot_status, orientation=None, clutch=None):
    cv2.rectangle(image, (0, 0), (360, 158 if orientation is None else 210), (30, 30, 30), -1)

    def put(text, row, color=(255, 255, 255)):
        cv2.putText(image, text, (12, 28 + row * 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2, cv2.LINE_AA)

    put(f"FPS:      {fps:5.1f}", 0, (180, 220, 180))
    put(f"Target:   {target[0]:6.1f} {target[1]:6.1f} {target[2]:6.1f} mm", 1)
    put(f"Grip:     {grip:5.2f}" if grip is not None else "Grip:       --", 2)
    put("Tracking: OK" if tracking else "Tracking: LOST (holding pose)", 3,
        (120, 230, 120) if tracking else (80, 180, 255))
    put(f"Robot:    {robot_status}", 4)
    if orientation is not None:
        put(f"RPY:      {orientation[0]:5.1f} {orientation[1]:5.1f} {orientation[2]:5.1f} deg", 5)
        put("Clutch:   FROZEN (fist)" if clutch else "Clutch:   LIVE (open)", 6,
            (80, 180, 255) if clutch else (120, 230, 120))


def _vec(values):
    return [float(v) for v in values]


def _landmark_xyz(lm):
    return [float(lm.x), float(lm.y), float(lm.z)]


def make_shell(args, source, robot, tel):
    """The v2 operator shell: a resizable window, mouse clicks, and the console kept for its log."""
    from ui.console import ConsoleTee
    from ui.shell import H, W, OperatorShell

    console = ConsoleTee(sys.stdout)
    sys.stdout = console
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    try:
        cv2.resizeWindow(WINDOW_NAME, W, H)
    except cv2.error:
        pass
    shell = OperatorShell(tel.bus, robot=robot, telemetry=tel, source_info=source.describe(),
                          ip=args.ip, dry_run=args.dry_run, dual_hand=args.dual_hand,
                          console=console, box_center=BOX_CENTER_MM, box_half=BOX_HALF_SIZE_MM,
                          window_name=WINDOW_NAME)
    try:
        cv2.setMouseCallback(WINDOW_NAME, shell.on_mouse)
    except cv2.error:
        pass
    return shell, console


def shell_live_values(results, fps, tracking, commanded, target, grip, gesture, lock_axis,
                      gripper_closed, orientation, clutch):
    from ui.shell import live_values

    vis = (None, None, None)
    if results.pose_landmarks is not None:
        lm = results.pose_landmarks.landmark
        vis = tuple(float(lm[j.value].visibility) for j in (
            PoseLandmark.RIGHT_SHOULDER, PoseLandmark.RIGHT_ELBOW, PoseLandmark.RIGHT_WRIST))
    return live_values(fps, tracking, vis, commanded, target, grip, gesture,
                       AXIS_NAMES[lock_axis] if lock_axis is not None else None, gripper_closed,
                       orientation, clutch)


def make_telemetry(args, source):
    """Build the Telemetry facade only when recording; otherwise return None (hooks are skipped)."""
    if not args.record:
        return None
    from telemetry.session import Telemetry

    meta = {
        "args": {k: (str(v) if v is not None and not isinstance(v, (bool, int, float)) else v)
                 for k, v in sorted(vars(args).items())},
        "source": source.describe(),
        "consent": bool(args.consent),
        "operator": args.operator,
        "tag": args.tag,
        "mode": "dry-run" if args.dry_run else "robot",
    }
    return Telemetry(record=True, root=args.sessions_dir, tag=args.tag, meta=meta)


def run(args):
    source_spec = args.source if args.source is not None else args.camera
    cap = FrameSource(source_spec, realtime=args.realtime, loop=args.loop)
    tel = None
    robot = None
    shell = console = sim_renderer = episodes = None
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Could not open camera {source_spec}")
        tel = make_telemetry(args, cap)  # after the source opened: no empty session folder
        if tel is None and args.ui == "v2":
            from telemetry.session import Telemetry

            tel = Telemetry(record=False)  # the shell reads the live bus; nothing is written
        arm_factory = None
        if args.sim:
            from simulation.sim_arm import SimArm

            def arm_factory():
                return SimArm(tool=args.sim_tool, seed=args.sim_seed, realtime=True)
        robot = None if args.dry_run else RobotLink("mujoco" if args.sim else args.ip, args.rate,
                                                    telemetry=tel, observer_backend=args.observer,
                                                    arm_factory=arm_factory)
        if args.ui == "v2":
            shell, console = make_shell(args, cap, robot, tel)
        if robot is not None:
            robot.connect()
        if shell is not None and args.sim:
            from simulation.render import SceneRenderer, SimHandle

            sim_renderer = SceneRenderer(robot.arm)
            shell.sim = SimHandle(robot.arm, sim_renderer)
        if args.sim and args.record:
            from simulation.recorder import HumanEpisodes

            episodes = HumanEpisodes(Path(args.sessions_dir) / "sim", robot, sim_renderer,
                                     {"tool": args.sim_tool, "orientation_varies": bool(args.dual_hand)})
            if shell is not None:
                shell.sim.on_reset.append(episodes.on_reset)

        target_filter = TargetFilter(BOX_CENTER_MM)
        target = BOX_CENTER_MM.copy()
        orientation_filter = TargetFilter(np.zeros(3))
        orientation = np.zeros(3)
        clutch = Clutch()
        pinch = PinchDetector()
        axis_lock = AxisLock()
        commanded = BOX_CENTER_MM.copy()
        gesture = None
        grip = None
        fps = 0.0
        prev_time = time.perf_counter()
        frame_idx = 0
        was_tracking = None

        with mp_holistic.Holistic(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            model_complexity=1,
        ) as holistic:
            while True:
                rec = FrameRecord(frame_idx=frame_idx, t_grab_start_ns=now_ns()) if tel else None
                ok, frame = cap.read()
                if not ok:
                    if cap.finished:
                        break
                    continue
                if rec is not None:
                    rec.t_grab_end_ns = now_ns()

                image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image.flags.writeable = False
                results = holistic.process(image)
                image.flags.writeable = True
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                if rec is not None:
                    rec.t_pose_end_ns = now_ns()

                tracking = (results.pose_landmarks is not None
                            and results.pose_world_landmarks is not None
                            and arm_visible(results.pose_landmarks))
                if tracking:
                    offset = arm_to_offset(results.pose_world_landmarks)
                    if offset is not None:
                        raw_target = offset_to_target(offset)
                        target = target_filter.update(raw_target)
                        if rec is not None:
                            rec.offset = _vec(offset)
                            rec.target_raw = _vec(raw_target)
                    else:
                        tracking = False

                left_hand, right_hand = operator_hands(results, args.swap_hands)

                if right_hand:
                    grip = grip_value(right_hand)

                height, width = frame.shape[:2]
                if right_hand:
                    gesture = pinch.update(right_hand, width, height)
                else:
                    pinch.reset()
                    gesture = None
                gripper_closed = gesture == "index"
                lock_axis = GESTURE_AXIS.get(gesture)
                commanded = axis_lock.update(lock_axis, target, commanded)

                if args.dual_hand and left_hand:
                    clutch.update(hand_openness(left_hand, width, height))
                    if not clutch.engaged:
                        angles = hand_to_angles(left_hand, width, height)
                        if angles is not None:
                            orientation = orientation_filter.update(angles_to_offset(angles))
                            if rec is not None:
                                rec.lhand = _vec(angles)

                if rec is not None:
                    rec.t_map_end_ns = now_ns()
                if robot is not None:
                    robot.set_gripper(gripper_closed)
                    robot.set_goal(commanded, orientation if args.dual_hand else None)
                if episodes is not None:
                    episodes.frame(gripper_closed)
                if rec is not None:
                    rec.t_goal_set_ns = now_ns()

                overlay = shell is None or shell.overlay
                if overlay and results.pose_landmarks:
                    draw_arm(image, results.pose_landmarks, tracking)

                for hand in (results.left_hand_landmarks, results.right_hand_landmarks):
                    if overlay and hand:
                        mp_drawing.draw_landmarks(
                            image, hand, mp_holistic.HAND_CONNECTIONS,
                            mp_styles.get_default_hand_landmarks_style(),
                            mp_styles.get_default_hand_connections_style())

                if overlay and right_hand:
                    draw_pinch(image, right_hand, gesture)

                now = time.perf_counter()
                dt = now - prev_time
                prev_time = now
                if dt > 0:
                    fps = 1.0 / dt if fps == 0 else 0.9 * fps + 0.1 * (1.0 / dt)

                image = cv2.flip(image, 1)
                for hand, text in ((left_hand, "L"), (right_hand, "R")):
                    if overlay and hand:
                        draw_hand_label(image, hand, text)
                if shell is not None:
                    # v2: the data lives in the shell's panels, not on the video
                    cv2.imshow(WINDOW_NAME, shell.render(image, shell_live_values(
                        results, fps, tracking, commanded, target, grip, gesture, lock_axis,
                        gripper_closed, orientation if args.dual_hand else None,
                        clutch.engaged if args.dual_hand else None)))
                else:
                    status = "DRY RUN" if robot is None else robot.status
                    if args.dual_hand:
                        draw_overlay(image, fps, commanded, grip, tracking, status,
                                     orientation, clutch.engaged)
                    else:
                        draw_overlay(image, fps, commanded, grip, tracking, status)
                    draw_gesture_status(image, gripper_closed, lock_axis)
                    cv2.imshow(WINDOW_NAME, image)

                if rec is not None:
                    rec.t_render_end_ns = now_ns()
                    _fill_frame_record(rec, results, tracking, target, commanded, gesture,
                                       lock_axis, gripper_closed, orientation, clutch, args)
                    if was_tracking is not None and tracking != was_tracking:
                        tel.bus.event("tracking_regained" if tracking else "tracking_lost",
                                      t_ns=rec.t_pose_end_ns, frame_idx=frame_idx)
                    was_tracking = tracking
                    tel.bus.put(rec)
                frame_idx += 1

                if shell is not None and hasattr(cv2, "pollKey"):
                    # v2: pollKey does not sleep. waitKey(1) costs ~15 ms on Windows (timer tick).
                    key = cv2.pollKey() & 0xFF
                else:
                    key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                # v2 view keys (1-5, Tab, S, W, H, F); the shell never takes E, Y, Q or Esc
                used = shell is not None and shell.handle_key(key)
                if robot is not None:
                    # SAFETY: E then Y is the only way out of HALTED. Every rendered frame is
                    # reported, so the link knows HALTED was actually on screen before E counts.
                    robot.request_reenable(None if used else key)
    finally:
        # SAFETY: shut the robot down (tool off, stop) first, so a slow or failing camera release
        # cannot keep it from running. Telemetry is closed last, whatever else failed.
        try:
            try:
                if robot is not None:
                    robot.shutdown()
            finally:
                if episodes is not None:
                    episodes.close()
                if sim_renderer is not None:
                    sim_renderer.close()
                cap.release()
                cv2.destroyAllWindows()
        finally:
            if tel is not None:
                try:
                    tel.close()
                    if tel.session is not None:
                        print(f"session saved: {tel.session.path}")
                except Exception as exc:  # telemetry must not turn a clean exit into a crash
                    print(f"[telemetry] close failed: {exc!r}", flush=True)
            if console is not None:
                sys.stdout = console.stream


def _fill_frame_record(rec, results, tracking, target, commanded, gesture, lock_axis,
                       gripper_closed, orientation, clutch, args):
    rec.tracking = tracking
    if results.pose_landmarks is not None:
        lm = results.pose_landmarks.landmark
        rec.vis_shoulder = float(lm[PoseLandmark.RIGHT_SHOULDER.value].visibility)
        rec.vis_elbow = float(lm[PoseLandmark.RIGHT_ELBOW.value].visibility)
        rec.vis_wrist = float(lm[PoseLandmark.RIGHT_WRIST.value].visibility)
        rec.wr_img = _landmark_xyz(lm[PoseLandmark.RIGHT_WRIST.value])
    if results.pose_world_landmarks is not None:
        wl = results.pose_world_landmarks.landmark
        rec.sh_w = _landmark_xyz(wl[PoseLandmark.RIGHT_SHOULDER.value])
        rec.el_w = _landmark_xyz(wl[PoseLandmark.RIGHT_ELBOW.value])
        rec.wr_w = _landmark_xyz(wl[PoseLandmark.RIGHT_WRIST.value])
    rec.target_filt = _vec(target)
    rec.commanded = _vec(commanded)
    rec.gesture = gesture
    rec.axis_lock = AXIS_NAMES[lock_axis] if lock_axis is not None else None
    rec.gripper_cmd = bool(gripper_closed)
    if args.dual_hand:
        rec.orient_offset = _vec(orientation)
        rec.clutch = bool(clutch.engaged)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="CV4HAL MediaPipe to UFACTORY Lite 6 bridge",
        epilog="Keys in the video window: q or Esc quits (the gripper/suction is turned off on "
               "exit). After any robot error the bridge stops sending motion commands and shows "
               "HALTED; to re-enable the arm press e, then y within 3 s.")
    # SIM-TO-REAL: Simulator (default). Comment this line out to use the real Lite 6.
    parser.add_argument("--ip", default="127.0.0.1", help="robot or simulator IP")
    # SIM-TO-REAL: Real Lite 6. Uncomment this line (and comment the one above) to connect to the real arm.
    # parser.add_argument("--ip", default="192.168.1.XXX", help="robot or simulator IP")  # replace XXX with the Lite 6 IP (docs/SIM_TO_REAL.md, section 1)
    # SIM-TO-REAL: Alternatively, leave the default alone and pass the IP at run time: ./run.sh sim --ip <lite6-ip>
    parser.add_argument("--camera", type=int, default=0, help="camera index (alias of --source N)")
    parser.add_argument("--rate", type=float, default=SERVO_RATE_HZ, help="servo rate in Hz")
    parser.add_argument("--dual-hand", action="store_true",
                        help="left hand sets the TCP orientation, closed fist freezes it")
    parser.add_argument("--swap-hands", action="store_true",
                        help="swap the left and right hand assignment")
    parser.add_argument("--dry-run", action="store_true",
                        help="run tracking and compute targets without connecting to the robot")

    src = parser.add_argument_group("input")
    src.add_argument("--source", default=None,
                     help="camera index or path to a video file (overrides --camera)")
    src.add_argument("--realtime", action="store_true",
                     help="video files: play at the file's FPS instead of as fast as possible")
    src.add_argument("--loop", action="store_true", help="video files: restart at the end")

    rec = parser.add_argument_group("recording (nothing is written without --record)")
    rec.add_argument("--record", action="store_true",
                     help="write a session folder under --sessions-dir (see docs/TELEMETRY.md)")
    rec.add_argument("--consent", action="store_true",
                     help="the operator gave written consent to be recorded (stored in session.json)")
    rec.add_argument("--tag", default=None, help="short label appended to the session folder")
    rec.add_argument("--operator", default=None, help="pseudonymous operator id (no real names)")
    rec.add_argument("--sessions-dir", default=str(SESSIONS_DIR),
                     help="where session folders go (default: sessions/ in the repository)")
    parser.add_argument("--ui", choices=("v1", "v2"), default="v1",
                        help="v1: the Expo view (default). v2: the operator shell with views for "
                             "telemetry, analytics, log and connections (docs/OPERATOR_UI.md)")
    rec.add_argument("--observer", choices=("raw_socket", "sdk_callback"), default=None,
                     help="how controller reports are read (docs/TELEMETRY.md); default raw_socket")
    sim = parser.add_argument_group("physics simulation (optional, docs/SIMULATION.md)")
    sim.add_argument("--sim", choices=("mujoco",), default=None,
                     help="drive a MuJoCo Lite 6 instead of a robot or the UFACTORY simulator")
    sim.add_argument("--sim-tool", choices=("suction", "gripper"), default="suction")
    sim.add_argument("--sim-seed", type=int, default=0, help="where the part starts")
    args = parser.parse_args(argv)
    if args.sim:
        import simulation

        if not simulation.is_available():
            parser.error(simulation.INSTALL_HINT)
        if args.dry_run:
            parser.error("--sim drives the simulated arm; it cannot be combined with --dry-run")
        if args.ip != parser.get_default("ip"):
            parser.error("--sim never connects to a robot; drop --ip")
        if args.observer == "raw_socket":
            parser.error("--sim reads reports from the simulated arm: use --observer sdk_callback")
        args.observer = "sdk_callback"
    elif args.observer is None:
        args.observer = "raw_socket"
    return args


if __name__ == "__main__":
    run(parse_args())

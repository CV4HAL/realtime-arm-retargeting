import argparse
import threading
import time

import cv2
import mediapipe as mp
import numpy as np

from holistic_tracking import grip_value, hand_openness, scaled_points
from pinch import AXIS_NAMES, GESTURE_AXIS, PINCH_FINGERS, AxisLock, PinchDetector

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
# Re-enable key rules. A held key auto-repeats: first after an initial delay (up to ~1 s on common
# OS settings), then every 33-400 ms. A press counts only if E was released for REENABLE_FRESH_GAP_S
# over at least REENABLE_FRESH_FRAMES rendered frames (a stalled vision loop is not a release), and
# only REENABLE_MIN_HALT_S after the halt, longer than any initial repeat delay.
REENABLE_MIN_HALT_S = 1.5
REENABLE_FRESH_GAP_S = 0.5
REENABLE_FRESH_FRAMES = 3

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
    def __init__(self, ip, rate_hz):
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
        # SAFETY: after any error the link is HALTED until the operator presses the re-enable key.
        self.halted = False
        self.halted_at = 0.0
        self.reenable_event = threading.Event()
        self.reenable_requested_at = 0.0
        self.reenable_released_since = -1e9
        self.reenable_frames_released = REENABLE_FRESH_FRAMES

    def connect(self):
        from xarm.wrapper import XArmAPI

        self.status = "CONNECTING"
        # SIM-TO-REAL: no change needed, self.ip comes from --ip. On the real arm this opens a
        # connection to the physical controller, so check the IP twice before running.
        self.arm = XArmAPI(self.ip)
        if not self.arm.connected:
            raise ConnectionError(f"Could not connect to the robot at {self.ip}")
        self.prepare()
        self.go_home()
        self.start_servo()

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
        self.status = "HOMING"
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
        self.status = "SERVO"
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
        if closed:
            self.arm.close_lite6_gripper(sync=False)
        else:
            self.arm.open_lite6_gripper(sync=False)

    def servo_loop(self):
        next_tick = time.perf_counter()
        while not self.stop_event.is_set():
            # Re-enabling runs here, in the servo thread, so the arm is never driven from two threads.
            if self.reenable_event.is_set():
                self.reenable_event.clear()
                # Only a key press made well after this halt counts: a press from before the fault,
                # or a key held down, must not re-enable after a new fault (Bug 2).
                early = self.reenable_requested_at < self.halted_at + REENABLE_MIN_HALT_S
                if self.halted and early:
                    print("[safety] E ignored: wait until the arm has been HALTED for "
                          f"{REENABLE_MIN_HALT_S:.1f} s, then press it again", flush=True)
                if (self.halted and not early and not self.stop_event.is_set()
                        and self.recover()):
                    self.halted = False
                    self.status = "SERVO"
                    # Restart the schedule: re-enabling took time, and catching up would send
                    # several commands back-to-back, faster than one step per period. Go back to
                    # the top so a shutdown that started meanwhile is seen before any command.
                    next_tick = time.perf_counter()
                    continue
            if self.halted:
                # SAFETY: while halted nothing is sent and the command does not drift towards the
                # operator's goal, so re-enabling cannot start with a jump (Bug 2b).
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
            # SIM-TO-REAL: this is the call that moves the real arm (30 Hz by default). The workspace
            # limit is only the software box (BOX_CENTER_MM +/- BOX_HALF_SIZE_MM); there is no controller-side limit yet.
            code = self.arm.set_servo_cartesian([*self.command, *angles], is_radian=False)
            if code != 0 or self.arm.error_code != 0:
                # SAFETY: no automatic recovery. Stay halted until the operator presses E.
                self.halted = True
                self.halted_at = time.perf_counter()
                self.reenable_event.clear()
                self.status = f"HALTED {code}/{self.arm.error_code} - press E to re-enable"
                print(f"[safety] {self.status}", flush=True)
            else:
                self.status = "SERVO"
            next_tick += self.period
            time.sleep(max(0.0, next_tick - time.perf_counter()))

    def request_reenable(self, pressed=True):
        """Called from the vision thread on every frame: pressed=True when E was read this frame.
        Never touches the arm: it only records a request that the servo thread handles.

        A press counts only if E was released for REENABLE_FRESH_GAP_S over at least
        REENABLE_FRESH_FRAMES frames, so a key held down (auto-repeat) or a stalled vision loop
        cannot produce a second request.
        """
        now = time.perf_counter()
        if not pressed:
            if self.reenable_frames_released == 0:
                self.reenable_released_since = now
            self.reenable_frames_released += 1
            return
        fresh = (self.reenable_frames_released >= REENABLE_FRESH_FRAMES
                 and now - self.reenable_released_since >= REENABLE_FRESH_GAP_S)
        self.reenable_frames_released = 0
        if fresh:
            self.reenable_requested_at = now
            self.reenable_event.set()

    def recover(self):
        """Manual re-enable, run by the servo thread after the operator pressed E.

        Clears the error, re-enables motion and resynchronises the command with the pose the
        controller reports, so limit_step moves the arm from where it really is. Returns True on
        success; on any failure the link stays halted and waits for another key press.
        """
        print("[safety] re-enable requested", flush=True)
        codes = [self.arm.clean_error(), self.arm.clean_warn(),
                 self.arm.motion_enable(enable=True), self.arm.set_mode(1), self.arm.set_state(0)]
        code, pose = self.arm.get_position()
        # The SDK maps some failures of motion_enable/set_mode/set_state to 0, so success is judged
        # by the arm's state too, read fresh: no error left, not stopped, not paused. Code 2 (a
        # warning) is not fatal.
        self.arm.get_err_warn_code()
        state = getattr(self.arm, "state", 0)
        ok = (all(c in (0, 2) for c in codes) and code == 0 and pose is not None and len(pose) >= 6
              and self.arm.error_code == 0 and state not in (3, 4, 5))
        if not ok:
            self.status = f"HALTED re-enable failed ({self.arm.error_code}) - press E"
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
            self.status = "DISCONNECTED"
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


def run(args):
    robot = None if args.dry_run else RobotLink(args.ip, args.rate)
    cap = cv2.VideoCapture(args.camera)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Could not open camera {args.camera}")
        if robot is not None:
            robot.connect()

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

        with mp_holistic.Holistic(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            model_complexity=1,
        ) as holistic:
            while True:
                ok, frame = cap.read()
                if not ok:
                    continue

                image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image.flags.writeable = False
                results = holistic.process(image)
                image.flags.writeable = True
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

                tracking = (results.pose_landmarks is not None
                            and results.pose_world_landmarks is not None
                            and arm_visible(results.pose_landmarks))
                if tracking:
                    offset = arm_to_offset(results.pose_world_landmarks)
                    if offset is not None:
                        target = target_filter.update(offset_to_target(offset))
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

                if robot is not None:
                    robot.set_gripper(gripper_closed)
                    robot.set_goal(commanded, orientation if args.dual_hand else None)

                if results.pose_landmarks:
                    draw_arm(image, results.pose_landmarks, tracking)
                    
                for hand in (results.left_hand_landmarks, results.right_hand_landmarks):
                    if hand:
                        mp_drawing.draw_landmarks(
                            image, hand, mp_holistic.HAND_CONNECTIONS,
                            mp_styles.get_default_hand_landmarks_style(),
                            mp_styles.get_default_hand_connections_style())

                if right_hand:
                    draw_pinch(image, right_hand, gesture)

                now = time.perf_counter()
                dt = now - prev_time
                prev_time = now
                if dt > 0:
                    fps = 1.0 / dt if fps == 0 else 0.9 * fps + 0.1 * (1.0 / dt)

                image = cv2.flip(image, 1)
                for hand, text in ((left_hand, "L"), (right_hand, "R")):
                    if hand:
                        draw_hand_label(image, hand, text)
                status = "DRY RUN" if robot is None else robot.status
                if args.dual_hand:
                    draw_overlay(image, fps, commanded, grip, tracking, status,
                                 orientation, clutch.engaged)
                else:
                    draw_overlay(image, fps, commanded, grip, tracking, status)
                draw_gesture_status(image, gripper_closed, lock_axis)
                cv2.imshow(WINDOW_NAME, image)

                raw_key = cv2.waitKey(1)
                key = raw_key & 0xFF
                if key in (ord("q"), 27):
                    break
                if robot is not None:
                    # SAFETY: E is the only way out of HALTED. Every frame is reported (pressed or
                    # not) so a held key or a stalled loop cannot count as a second press. The raw
                    # code is compared so that other keys masked to 0x65/0x45 do not count.
                    robot.request_reenable(raw_key in (ord("e"), ord("E")))
    finally:
        # SAFETY: shut the robot down (tool off, stop) first, so a slow or failing camera release
        # cannot keep it from running.
        try:
            if robot is not None:
                robot.shutdown()
        finally:
            cap.release()
            cv2.destroyAllWindows()


def parse_args():
    parser = argparse.ArgumentParser(
        description="CV4HAL MediaPipe to UFACTORY Lite 6 bridge",
        epilog="Keys in the video window: q or Esc quits (the gripper/suction is turned off on "
               "exit); e re-enables the arm after an error. After any robot error the bridge "
               "stops sending motion commands and shows HALTED; wait 1.5 s, then press e once.")
    # SIM-TO-REAL: Simulator (default). Comment this line out to use the real Lite 6.
    parser.add_argument("--ip", default="127.0.0.1", help="robot or simulator IP")
    # SIM-TO-REAL: Real Lite 6. Uncomment this line (and comment the one above) to connect to the real arm.
    # parser.add_argument("--ip", default="192.168.1.XXX", help="robot or simulator IP")  # replace XXX with the Lite 6 IP (docs/SIM_TO_REAL.md, section 1)
    # SIM-TO-REAL: Alternatively, leave the default alone and pass the IP at run time: ./run.sh sim --ip <lite6-ip>
    parser.add_argument("--camera", type=int, default=0, help="camera index")
    parser.add_argument("--rate", type=float, default=SERVO_RATE_HZ, help="servo rate in Hz")
    parser.add_argument("--dual-hand", action="store_true",
                        help="left hand sets the TCP orientation, closed fist freezes it")
    parser.add_argument("--swap-hands", action="store_true",
                        help="swap the left and right hand assignment")
    parser.add_argument("--dry-run", action="store_true",
                        help="run tracking and compute targets without connecting to the robot")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())

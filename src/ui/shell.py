"""Operator shell (--ui v2): one OpenCV window laid out like a small desktop.

    top bar   FrED Factory | CV4HAL, the five views, robot state, REC, SIM / REAL target
    views     1 OPERATE  2 TELEMETRY  3 ANALYTICS  4 LOG  5 CONNECTIONS
    dock      view toggles (they only change what is drawn), the safety keys, the last message

Keys: 1-5 or Tab switch views; S overlay, W trail, H help, F full screen. Clicking a view tab or
a toggle chip does the same. E then Y (re-enable) and Q / Esc (quit) stay with sim_bridge: the
shell never consumes them, and nothing here talks to the robot. The shell only reads the
telemetry bus, the console lines and a few RobotLink attributes.

Nothing is drawn over the video except what v1 draws there (arm, hands, L/R labels, pinch), and
the HALTED banner, which sits above the video, not on it.
"""
import json
import time

import cv2
import numpy as np

from telemetry import codes
from ui import theme as T
from ui import widgets as wd

W, H = 1600, 900
TOP, DOCK, M = 44, 40, 12
CONTENT_Y = TOP + M
CONTENT_B = H - DOCK - M
VIEWS = ("OPERATE", "TELEMETRY", "ANALYTICS", "LOG", "CONNECTIONS")
TRAIL_S = 2.0
TIMING_WINDOW_S = 5.0
STATS_EVERY_S = 0.25
ORIENTATION_LIMITS_DEG = (30.0, 30.0, 45.0)
SAFETY_NOTES = (
    "Keep the physical e-stop within reach.",
    "After any robot error the arm stays HALTED:",
    "nothing is sent until E, then Y within 3 s.",
    "Re-enabling starts from where the arm really is.",
    "Q / Esc turns the gripper and suction off.",
    "Views and toggles never send anything to the arm.",
)
RESERVED_KEYS = {ord("e"), ord("E"), ord("y"), ord("Y"), ord("q"), ord("Q"), 27}

HELP = (
    ("1 - 5, Tab", "switch view (or click a tab)"),
    ("S", "arm and hand overlay on the video"),
    ("W", "2 s trail in the workspace plots"),
    ("F", "full screen"),
    ("H", "this help"),
    ("E, then Y", "re-enable the arm after HALTED (Y within 3 s)"),
    ("Q / Esc", "quit: the gripper / suction is turned off"),
    ("index + thumb", "close the gripper while pinched"),
    ("middle + thumb", "lock motion to Z"),
    ("ring + thumb", "lock motion to X"),
)


def _ns():
    return time.perf_counter_ns()


def _attr(record, name):
    v = getattr(record, name, None)
    return None if v is None else v


def _finite(values):
    a = np.asarray([v for v in values if v is not None], dtype=float)
    return a[np.isfinite(a)]


def _pct(values, q):
    a = _finite(values)
    return float(np.percentile(a, q)) if a.size else None


def _rate_hz(stamps_ns, window_s=2.0):
    t = _finite(stamps_ns)
    if t.size < 2:
        return None
    t = t[t >= t[-1] - window_s * 1e9]
    if t.size < 2 or t[-1] <= t[0]:
        return None
    return (t.size - 1) / ((t[-1] - t[0]) / 1e9)


class OperatorShell:
    def __init__(self, bus, robot=None, telemetry=None, source_info=None, ip=None, dry_run=False,
                 dual_hand=False, console=None, box_center=(250.0, 0.0, 200.0),
                 box_half=(100.0, 150.0, 100.0), window_name=None, sim=None):
        self.bus = bus
        self.robot = robot
        self.telemetry = telemetry
        self.source_info = source_info or {}
        self.ip = ip
        self.dry_run = dry_run
        self.dual_hand = dual_hand
        self.console = console
        self.box_center = np.asarray(box_center, float)
        self.box_half = np.asarray(box_half, float)
        self.window_name = window_name
        self.sim = sim            # simulation.render.SimHandle with --sim, else None
        self.last_texts = []
        self.view = "OPERATE"
        self.overlay = True
        self.trail = True
        self.help = False
        self.fullscreen = False
        self.t0_ns = _ns()
        self.hits = []          # (x, y, w, h, action) for mouse clicks, rebuilt every render
        self._stats = None
        self._stats_t = 0.0
        self._kind_counts = {}
        self._last_event_t = 0
        self._canvas = np.empty((H, W, 3), np.uint8)
        self._desk = np.full((H, W, 3), T.DESK, np.uint8)

    @property
    def views(self):
        return VIEWS + ("SIM",) if self.sim is not None else VIEWS

    # -- input ------------------------------------------------------------------------------
    def handle_key(self, key):
        """Returns True if the shell used the key. Never uses the safety or quit keys."""
        if key is None or key < 0 or key == 255 or key in RESERVED_KEYS:
            return False
        ch = chr(key).lower() if key < 128 else ""
        views = self.views
        if ch.isdigit() and 1 <= int(ch) <= len(views):
            self.view = views[int(ch) - 1]
        elif key == 9:  # Tab
            self.view = views[(views.index(self.view) + 1) % len(views)] if self.view in views else views[0]
        elif ch in ("r", "x") and self.view == "SIM" and self.sim is not None:
            self._sim_key(ch)
        elif ch == "s":
            self.overlay = not self.overlay
        elif ch == "w":
            self.trail = not self.trail
        elif ch == "h":
            self.help = not self.help
        elif ch == "f":
            self.toggle_fullscreen()
        else:
            return False
        return True

    def _sim_key(self, ch):
        if ch == "x":
            self.sim.emergency_stop()
            print("[sim] emergency stop", flush=True)
            return
        robot = self.robot
        servoing = robot is not None and not getattr(robot, "halted", False) and \
            getattr(robot, "status", "") == "SERVO"
        if servoing:
            # resetting the scene under a servoing arm would make it jump
            print("[sim] R ignored while servoing: stop (X) or wait for HALTED first", flush=True)
            return
        self.sim.reset()
        print("[sim] scene reset", flush=True)

    def toggle_fullscreen(self):
        self.fullscreen = not self.fullscreen
        if self.window_name:
            try:
                cv2.setWindowProperty(self.window_name, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL)
            except cv2.error:
                pass

    def on_mouse(self, event, x, y, flags=None, param=None):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        for hx, hy, hw, hh, action in self.hits:
            if hx <= x < hx + hw and hy <= y < hy + hh:
                action()
                return

    # -- state ------------------------------------------------------------------------------
    def _robot_state(self, live):
        """(label, level): level is None for normal, 'warn' or 'alarm'."""
        robot = self.robot
        if robot is None:
            return "DRY RUN - robot not connected", None
        status = getattr(robot, "status", "") or ""
        if status.startswith("SERVO THREAD STOPPED"):
            return status, "alarm"
        if getattr(robot, "halted", False):
            return status or "HALTED", "alarm"
        if status in ("SERVO",):
            return status, None
        return status or "OFFLINE", "warn"

    def _update_event_counts(self):
        for e in self.bus.recent("events"):
            if e.t_ns > self._last_event_t:
                self._kind_counts[e.kind] = self._kind_counts.get(e.kind, 0) + 1
        events = self.bus.recent("events", 1)
        if events:
            self._last_event_t = max(self._last_event_t, events[-1].t_ns)

    def _timing(self):
        now = time.perf_counter()
        if self._stats is not None and now - self._stats_t < STATS_EVERY_S:
            return self._stats
        frames = self.bus.recent("frames")
        if frames:
            last = frames[-1].t_grab_start_ns or 0
            frames = [f for f in frames if (f.t_grab_start_ns or 0) >= last - TIMING_WINDOW_S * 1e9]

        def stage(a, b):
            return [(_attr(f, b) - _attr(f, a)) / 1e6 for f in frames
                    if _attr(f, a) is not None and _attr(f, b) is not None]

        gaps = [((b.t_grab_start_ns or 0) - (a.t_render_end_ns or 0)) / 1e6
                for a, b in zip(frames, frames[1:]) if a.t_render_end_ns and b.t_grab_start_ns]
        starts = [f.t_grab_start_ns for f in frames]
        loop = 1e9 / np.diff(_finite(starts)) if len(starts) > 1 else np.array([])
        servo = self.bus.recent("servo")
        sends = _finite([s.t_send_start_ns for s in servo])
        intervals = np.diff(sends) / 1e6 if sends.size > 1 else np.array([])
        stats = {
            "stages": [("capture", stage("t_grab_start_ns", "t_grab_end_ns")),
                       ("pose (MediaPipe)", stage("t_grab_end_ns", "t_pose_end_ns")),
                       ("map + goal", stage("t_pose_end_ns", "t_goal_set_ns")),
                       ("draw + show", stage("t_goal_set_ns", "t_render_end_ns")),
                       ("wait for next frame", gaps)],
            "loop_hz": loop[np.isfinite(loop)] if loop.size else loop,
            "servo_ms": intervals[-600:],
            "servo_hz": _rate_hz(sends),
        }
        stats["pct"] = {name: (_pct(vals, 50), _pct(vals, 95))
                        for name, vals in stats["stages"] + [("servo interval", list(stats["servo_ms"]))]}
        stats["tracking_error"] = self._tracking_error(servo, self.bus.recent("robot_fast"))
        self._stats = stats
        self._stats_t = now
        return stats

    # -- render -----------------------------------------------------------------------------
    def render(self, image, live):
        """Compose the whole window for this frame. `image` is the mirrored camera frame with the
        v1 drawings on it; `live` holds this frame's values (fps, tracking, commanded, ...)."""
        canvas = self._canvas
        np.copyto(canvas, self._desk)
        wd.record_texts(True)
        self.hits = []
        self._update_event_counts()
        state, level = self._robot_state(live)
        self._top_bar(canvas, state, level)
        getattr(self, "_view_" + self.view.lower())(canvas, image, live, state, level)
        self._dock(canvas, level)
        if self.help:
            self._help(canvas)
        self.last_texts = wd.record_texts(False)
        return canvas

    # -- chrome -----------------------------------------------------------------------------
    def _top_bar(self, img, state, level):
        wd.fill(img, 0, 0, W, TOP, T.TEC_BLUE)
        wd.fill(img, 0, TOP - 3, W, 3, T.TEC_BLUE_DARK)
        wd.text(img, "FrED Factory", 16, 28, T.ON_BLUE, 0.62, bold=True)
        wd.text(img, "CV4HAL", 168, 28, T.ON_BLUE_MUTED, 0.5)
        x = 262
        for i, name in enumerate(self.views, 1):
            label = f"{i} {name}"
            w = wd.text_width(label, T.S_BODY) + 22
            if name == self.view:
                wd.fill(img, x, 7, w, TOP - 10, T.ON_BLUE)
                wd.text(img, label, x + 11, 28, T.TEC_BLUE, T.S_BODY, bold=True)
            else:
                wd.text(img, label, x + 11, 28, T.ON_BLUE, T.S_BODY)
            self.hits.append((x, 0, w, TOP, (lambda n=name: setattr(self, "view", n))))
            x += w + 4
        # robot state pill: neutral when normal, amber / red only when it is not
        px, pw = 980, 330
        if level == "alarm":
            wd.fill(img, px, 7, pw, TOP - 14, T.ALARM)
            wd.text(img, state[:44], px + 10, 27, T.ON_BLUE, T.S_BODY, bold=True)
        elif level == "warn":
            wd.fill(img, px, 7, pw, TOP - 14, T.WARN)
            wd.text(img, state[:44], px + 10, 27, T.ON_BLUE, T.S_BODY, bold=True)
        else:
            wd.outline(img, px, 7, pw, TOP - 14, T.ON_BLUE_MUTED)
            wd.text(img, state[:44], px + 10, 27, T.ON_BLUE, T.S_BODY, bold=True)
        rec = self.telemetry is not None and getattr(self.telemetry, "session", None) is not None
        elapsed = (_ns() - self.t0_ns) / 1e9
        if rec:
            cv2.circle(img, (1330, 21), 6, T.ON_BLUE, -1, cv2.LINE_AA)
            wd.text(img, f"REC {int(elapsed // 60):02d}:{elapsed % 60:04.1f}", 1342, 27, T.ON_BLUE)
        else:
            cv2.circle(img, (1330, 21), 6, T.ON_BLUE_MUTED, 1, cv2.LINE_AA)
            wd.text(img, "REC off", 1342, 27, T.ON_BLUE_MUTED)
        if self.sim is not None:
            target = "SIM MUJOCO"
        elif self.dry_run:
            target = "NO ROBOT"
        elif self.ip in ("127.0.0.1", "localhost"):
            target = f"SIM {self.ip}"
        else:
            target = f"REAL ARM {self.ip}"
        wd.text_right(img, target, W - 14, 27, T.ON_BLUE, T.S_BODY, bold=not target.startswith("SIM"))

    def _dock(self, img, level):
        y = H - DOCK
        wd.fill(img, 0, y, W, DOCK, T.PANEL)
        cv2.line(img, (0, y), (W, y), T.RULE, 1)
        x = 12
        for label, attr in (("S overlay", "overlay"), ("W trail", "trail"), ("H help", "help")):
            x, rect = wd.chip(img, x, y + 8, label, on=getattr(self, attr))
            self.hits.append((*rect, (lambda a=attr: setattr(self, a, not getattr(self, a)))))
        x, rect = wd.chip(img, x, y + 8, "F full screen", on=self.fullscreen)
        self.hits.append((*rect, self.toggle_fullscreen))
        x += 12
        x, _ = wd.chip(img, x, y + 8, "E then Y  re-enable", active=level == "alarm")
        x, _ = wd.chip(img, x, y + 8, "Q quit")
        msg, color = self._last_message()
        wd.text(img, msg[:110], x + 14, y + 25, color, T.S_SMALL)

    def _last_message(self):
        lines = self.console.recent(1) if self.console is not None else []
        if lines:
            text = lines[-1][1]
            color = T.ALARM if "HALTED" in text or "failed" in text else (
                T.WARN if "ignored" in text or "WARNING" in text else T.INK_MUTED)
            return text, color
        return "nothing here talks to the robot: views only read telemetry", T.INK_DIM

    def _help(self, img):
        x, y, w = 996, CONTENT_Y, W - 996 - M
        h = 46 + 26 * len(HELP)
        cx, cy, cw = wd.panel(img, x, y, w, h, "HELP", "H to close")
        for i, (k, v) in enumerate(HELP):
            yy = cy + 26 + i * 26
            wd.text(img, k, cx, yy, T.TEC_BLUE, T.S_BODY, bold=True)
            wd.text(img, v, cx + 170, yy, T.INK)

    # -- shared panels ----------------------------------------------------------------------
    def _camera(self, img, image, x, y, w, h, title_right=""):
        cx, cy, cw = wd.panel(img, x, y, w, h, "CAMERA", title_right)
        wd.paste_fit(img, image, x + 1, cy + 1, w - 2, h - 26)
        return cy + 1

    def _system(self, img, x, y, w, h, state, level):
        st = self.bus.snapshot_state()
        fw = st.get("robot_firmware")
        right = ("lite 6  fw " + fw) if fw else ("dry run" if self.robot is None else "lite 6")
        cx, cy, cw = wd.panel(img, x, y, w, h, "SYSTEM", right, state=level)
        color = T.ALARM if level == "alarm" else (T.WARN if level == "warn" else T.INK)
        wd.text(img, state[:34], cx, cy + 32, color, T.S_BIG, bold=True)
        err, warn = st.get("robot_error"), st.get("robot_warn")
        if err:
            wd.text(img, st.get("robot_error_label") or codes.error_label(err), cx, cy + 56, T.ALARM)
        elif warn:
            wd.text(img, st.get("robot_warn_label") or codes.warn_label(warn), cx, cy + 56, T.WARN)
        else:
            mode, ms = st.get("robot_mode"), st.get("robot_state")
            detail = "no controller error" if self.robot is not None else "tracking only"
            if mode is not None:
                detail += f"    mode {mode}   state {ms}"
            wd.text(img, detail, cx, cy + 56, T.INK_MUTED)

    def _tracking(self, img, x, y, w, h, live):
        tracking = bool(live.get("tracking"))
        cx, cy, cw = wd.panel(img, x, y, w, h, "TRACKING", "OK" if tracking else "LOST",
                              state=None if tracking else "warn")
        for i, (name, v) in enumerate(zip(("shoulder", "elbow", "wrist"), live.get("vis") or (None,) * 3)):
            yy = cy + 22 + i * 20
            wd.text(img, name, cx, yy, T.INK_MUTED)
            low = v is not None and v < 0.5
            wd.bar(img, cx + 86, yy - 10, cw - 140, 10, v, T.WARN if low else T.INK, mark=0.5)
            wd.text_right(img, wd.fmt(v, 2), cx + cw, yy, T.WARN if low else T.INK)

    def _workspace(self, img, x, y, w, h, live):
        cx, cy, cw = wd.panel(img, x, y, w, h, "WORKSPACE", "dark commanded   blue reported   mm")
        pw = (cw - 12) // 2
        ph = h - 24 - 50
        st = self.bus.snapshot_state()
        rep = st.get("robot_tcp")
        cmd = live.get("commanded")
        frames = self.bus.recent("frames") if self.trail else []
        fast = self.bus.recent("robot_fast") if self.trail else []
        now = _ns()
        cmd_trail = [f.commanded for f in frames if f.t_grab_start_ns and f.t_grab_start_ns > now - TRAIL_S * 1e9]
        rep_trail = [r.tcp for r in fast if r.t_recv_ns > now - TRAIL_S * 1e9]
        for i, (a, b, label) in enumerate(((0, 1, "top  X-Y"), (0, 2, "side  X-Z"))):
            self._plot(img, cx + i * (pw + 12), cy + 10, pw, ph, a, b, label, cmd, rep, cmd_trail, rep_trail)
        yy = cy + ph + 32
        wd.text(img, "cmd " + " ".join(wd.fmt(v, 0) for v in (cmd if cmd is not None else [None] * 3)),
                cx, yy, T.COMMANDED)
        wd.text_right(img, "rep " + " ".join(wd.fmt(v, 0) for v in (rep[:3] if rep else [None] * 3)),
                      cx + cw, yy, T.REPORTED)

    def _plot(self, img, x, y, w, h, a, b, label, cmd, rep, cmd_trail, rep_trail):
        wd.fill(img, x, y, w, h, T.PANEL_ALT)
        wd.outline(img, x, y, w, h, T.RULE)
        lo = self.box_center - self.box_half * 1.25
        hi = self.box_center + self.box_half * 1.25

        def px(p):
            u = (p[a] - lo[a]) / (hi[a] - lo[a])
            v = (p[b] - lo[b]) / (hi[b] - lo[b])
            return int(x + u * (w - 1)), int(y + h - 1 - v * (h - 1))

        box0 = px(self.box_center - self.box_half)
        box1 = px(self.box_center + self.box_half)
        cv2.rectangle(img, (box0[0], box1[1]), (box1[0], box0[1]), T.RULE, 1)
        for trail, color in ((rep_trail, T.TRAIL_REP), (cmd_trail, T.TRAIL_CMD)):
            pts = _trail_points(trail, a, b, lo, hi, x, y, w, h)
            if len(pts) > 1:
                cv2.polylines(img, [pts], False, color, 1, cv2.LINE_AA)
        if rep:
            cv2.circle(img, px(rep), 6, T.REPORTED, -1, cv2.LINE_AA)
        if cmd is not None:
            cv2.circle(img, px(cmd), 5, T.COMMANDED, -1, cv2.LINE_AA)
        wd.text(img, label, x + 6, y + h - 7, T.INK_DIM, T.S_SMALL)

    def _timing_panel(self, img, x, y, w, h, live):
        stats = self._timing()
        fps = live.get("fps")
        cx, cy, cw = wd.panel(img, x, y, w, h, "TIMING", f"{wd.fmt(fps)} fps   last {TIMING_WINDOW_S:.0f} s")
        wd.text_right(img, "p50", cx + cw - 80, cy + 18, T.INK_DIM, T.S_SMALL)
        wd.text_right(img, "p95  ms", cx + cw, cy + 18, T.INK_DIM, T.S_SMALL)
        for i, (name, (p50, p95)) in enumerate(stats["pct"].items()):
            yy = cy + 38 + i * 18
            slow = name.startswith("wait") and p50 is not None and p50 > 10
            wd.text(img, name, cx, yy, T.INK_MUTED)
            wd.text_right(img, wd.fmt(p50), cx + cw - 80, yy, T.WARN if slow else T.INK)
            wd.text_right(img, wd.fmt(p95), cx + cw, yy, T.WARN if slow else T.INK)

    def _gripper(self, img, x, y, w, h, live):
        cx, cy, cw = wd.panel(img, x, y, w, h, "GRIPPER")
        closed = live.get("gripper_closed")
        wd.row(img, cx, cy + 24, cw, "commanded", "CLOSED" if closed else "OPEN")
        wd.row(img, cx, cy + 46, cw, "actual", "not reported", T.INK_DIM)
        gesture, axis = live.get("gesture"), live.get("lock_axis")
        wd.row(img, cx, cy + 68, cw, "pinch", gesture or "none")
        wd.row(img, cx, cy + 90, cw, "axis lock", axis or "free", T.WARN if axis else T.INK)
        wd.row(img, cx, cy + 112, cw, "commands sent", str(self._kind_counts.get("gripper_cmd", 0)))

    def _orientation(self, img, x, y, w, h, live):
        if not self.dual_hand:
            cx, cy, cw = wd.panel(img, x, y, w, h, "ORIENTATION", "off")
            wd.text(img, "start with --dual-hand to steer the", cx, cy + 30, T.INK_DIM)
            wd.text(img, "tool orientation with the left hand", cx, cy + 50, T.INK_DIM)
            return
        clutch = live.get("clutch")
        cx, cy, cw = wd.panel(img, x, y, w, h, "ORIENTATION", "FROZEN (fist)" if clutch else "LIVE",
                              state="warn" if clutch else None)
        o = live.get("orientation")
        for i, (name, lim) in enumerate(zip(("roll", "pitch", "yaw"), ORIENTATION_LIMITS_DEG)):
            yy = cy + 26 + i * 24
            v = None if o is None else float(o[i])
            near = v is not None and abs(v) > 0.9 * lim
            wd.text(img, name, cx, yy, T.INK_MUTED)
            wd.centred_bar(img, cx + 60, yy - 10, cw - 120, 10, v, lim, T.WARN if near else T.INK)
            wd.text_right(img, wd.fmt(v), cx + cw, yy, T.WARN if near else T.INK)

    def _log_lines(self, n):
        """Events and console lines merged by time: (t_ns, source, text, color)."""
        out = []
        for e in self.bus.recent("events"):
            color = {"halted": T.ALARM, "error": T.ALARM, "warn": T.WARN, "tracking_lost": T.WARN,
                     "drops": T.WARN}.get(e.kind, T.INK)
            if e.kind == "reenable" and '"ok": false' in e.detail_json:
                color = T.WARN
            if e.kind in ("gripper_cmd",):
                color = T.INK_MUTED
            out.append((e.t_ns, "event", f"{e.kind:<18} {_detail(e.detail_json)}", color))
        for t_ns, line in (self.console.recent() if self.console is not None else []):
            color = T.ALARM if "HALTED" in line or "failed" in line else (
                T.WARN if "ignored" in line or "WARNING" in line else T.INK_MUTED)
            out.append((t_ns, "console", line, color))
        out.sort(key=lambda r: r[0])
        return out[-n:]

    # -- views ------------------------------------------------------------------------------
    def _view_operate(self, img, image, live, state, level):
        cam_w, cam_h = 904, 24 + 678
        src = self.source_info
        right = f"{src.get('kind', 'camera')} {src.get('source', '')}  {src.get('width', '')}x{src.get('height', '')}"
        top = self._camera(img, image, M, CONTENT_Y, cam_w, cam_h, right)
        if level == "alarm":
            wd.fill(img, M + 1, top, cam_w - 2, 38, T.ALARM)
            msg = "ARM HALTED - nothing is being sent.   Press E, then Y within 3 s to re-enable."
            if state.startswith("SERVO THREAD STOPPED"):
                msg = "SERVO THREAD STOPPED - nothing is being sent. Quit with Q and restart."
            wd.text(img, msg, M + 16, top + 25, T.ON_BLUE, T.S_BODY, bold=True)
        ly = CONTENT_Y + cam_h + 8
        cx, cy, cw = wd.panel(img, M, ly, cam_w, CONTENT_B - ly, "LOG", "4 opens the full log")
        n = max(1, (CONTENT_B - cy - 8) // 20)
        for i, (_, _, line, color) in enumerate(self._log_lines(n)):
            wd.text(img, line[:118], cx, cy + 20 + i * 20, color, T.S_SMALL)
        x = M + cam_w + M
        w = W - x - M
        y = CONTENT_Y
        for height, draw in ((92, lambda yy: self._system(img, x, yy, w, 92, state, level)),
                             (96, lambda yy: self._tracking(img, x, yy, w, 96, live)),
                             (236, lambda yy: self._workspace(img, x, yy, w, 236, live)),
                             (172, lambda yy: self._timing_panel(img, x, yy, w, 172, live))):
            draw(y)
            y += height + 8
        half = (w - 8) // 2
        self._gripper(img, x, y, half, CONTENT_B - y, live)
        self._orientation(img, x + half + 8, y, w - half - 8, CONTENT_B - y, live)

    def _view_telemetry(self, img, image, live, state, level):
        self._camera(img, image, M, CONTENT_Y, 480, 24 + 360, "mini")
        self._system(img, M, CONTENT_Y + 392, 480, 92, state, level)
        st = self.bus.snapshot_state()
        y = CONTENT_Y + 492
        cx, cy, cw = wd.panel(img, M, y, 480, CONTENT_B - y, "CONTROLLER")
        sim = st.get("robot_is_simulation")
        rows = [("motion state", wd.fmt(st.get("robot_state"), 0)), ("mode", wd.fmt(st.get("robot_mode"), 0)),
                ("commands in cache", wd.fmt(st.get("robot_cmd_cache"), 0)),
                ("error / warn", f"{st.get('robot_error', 0) or 0} / {st.get('robot_warn', 0) or 0}"),
                ("simulation robot", "--" if sim is None else ("yes" if sim else "no")),
                ("temperatures", "simulator reports 0" if sim else " ".join(
                    wd.fmt(t, 0) for t in (st.get("robot_temps") or [])) or "--")]
        for i, (k, v) in enumerate(rows):
            wd.row(img, cx, cy + 26 + i * 24, cw, k, v)
        # joints, 5 s
        fast = self.bus.recent("robot_fast")
        now = _ns()
        recent = [r for r in fast if r.t_recv_ns > now - 5e9]
        x = M + 480 + M
        w = W - x - M
        cx, cy, cw = wd.panel(img, x, CONTENT_Y, w, 392, "JOINTS", f"deg   last 5 s   {len(recent)} reports")
        for j in range(6):
            yy = cy + 12 + j * 58
            vals = [r.joints[j] for r in recent if r.joints and r.joints[j] is not None]
            wd.text(img, f"J{j + 1}", cx, yy + 28, T.TEC_BLUE, T.S_BODY, bold=True)
            wd.sparkline(img, cx + 40, yy, cw - 140, 46, vals)
            wd.text_right(img, wd.fmt(vals[-1] if vals else None), cx + cw, yy + 28, T.INK)
        # tracking error: reported TCP against the last command sent before it
        y = CONTENT_Y + 400
        servo = self.bus.recent("servo")
        err = self._timing()["tracking_error"]
        cx, cy, cw = wd.panel(img, x, y, w, CONTENT_B - y, "TCP", "reported vs last command sent   mm")
        rep = st.get("robot_tcp")
        cmd = servo[-1].cmd if servo else None
        for i, axis in enumerate(("x", "y", "z", "roll", "pitch", "yaw")):
            col, rw = i % 3, i // 3
            xx = cx + col * (cw // 3)
            yy = cy + 26 + rw * 44
            wd.text(img, axis, xx, yy, T.INK_MUTED)
            wd.text(img, wd.fmt(rep[i] if rep else None), xx + 60, yy, T.REPORTED)
            wd.text(img, wd.fmt(cmd[i] if cmd else None), xx + 60, yy + 20, T.COMMANDED)
        yy = cy + 120
        wd.text(img, "distance from command", cx, yy, T.INK_MUTED)
        wd.text_right(img, f"p50 {wd.fmt(_pct(err, 50))}   p95 {wd.fmt(_pct(err, 95))} mm", cx + cw, yy)
        wd.sparkline(img, cx, yy + 10, cw, CONTENT_B - yy - 22 - cy + cy, err, lo=0)

    @staticmethod
    def _tracking_error(servo, fast, window_s=5.0):
        """|reported TCP - last command sent before it| in mm, for the last `window_s`."""
        if not servo or not fast:
            return []
        t_cmd = np.asarray([s.t_send_end_ns or s.t_send_start_ns or 0 for s in servo], float)
        cmd = np.asarray([(s.cmd or [None] * 3)[:3] for s in servo], dtype=float)
        t_rep = np.asarray([r.t_recv_ns for r in fast], float)
        keep = t_rep >= t_rep[-1] - window_s * 1e9
        rep = np.asarray([(r.tcp or [None] * 3)[:3] for r in fast], dtype=float)[keep]
        i = np.searchsorted(t_cmd, t_rep[keep]) - 1
        ok = i >= 0
        d = np.linalg.norm(rep[ok] - cmd[i[ok]], axis=1)
        return d[np.isfinite(d)].tolist()

    def _view_analytics(self, img, image, live, state, level):
        stats = self._timing()
        self._camera(img, image, M, CONTENT_Y, 480, 24 + 360, "mini")
        # loop rate histogram
        x, w = M + 480 + M, 520
        hz = np.asarray(stats["loop_hz"], float)
        cx, cy, cw = wd.panel(img, x, CONTENT_Y, w, 384, "VISION LOOP RATE", f"last {TIMING_WINDOW_S:.0f} s   Hz")
        if hz.size:
            bins = np.linspace(0, 60, 31)
            hist, _ = np.histogram(np.clip(hz, 0, 59.9), bins)
            bw = cw / len(hist)
            peak = max(1, hist.max())
            for i, v in enumerate(hist):
                if v == 0:
                    continue
                bh = v / peak * 270
                wd.fill(img, cx + i * bw, cy + 296 - bh, bw - 2, bh, T.INK if bins[i] >= 25 else T.WARN)
            for v in (0, 15, 30, 45, 60):
                wd.text(img, str(v), cx + v / 60 * (cw - 12), cy + 314, T.INK_DIM, T.S_SMALL)
            wd.text(img, f"p5 {np.percentile(hz, 5):.1f}    p50 {np.percentile(hz, 50):.1f}    "
                         f"p95 {np.percentile(hz, 95):.1f}", cx, cy + 344, T.INK)
        else:
            wd.text(img, "no frames yet", cx, cy + 40, T.INK_DIM)
        # where the frame time goes
        x2 = x + w + M
        w2 = W - x2 - M
        cx, cy, cw = wd.panel(img, x2, CONTENT_Y, w2, 384, "WHERE THE FRAME TIME GOES", "p50 ms")
        p50s = [(name, stats["pct"][name][0]) for name, _ in stats["stages"]]
        total = sum(v for _, v in p50s if v) or 1.0
        for i, (name, v) in enumerate(p50s):
            yy = cy + 30 + i * 56
            slow = name.startswith("wait") and v is not None and v > 10
            wd.text(img, name, cx, yy, T.INK_MUTED)
            bw = (cw - 90) * ((v or 0) / total)
            wd.fill(img, cx, yy + 8, max(2, bw), 16, T.WARN if slow else T.INK)
            wd.text(img, wd.fmt(v, 1, " ms"), cx + bw + 8, yy + 21, T.WARN if slow else T.INK)
        wd.text(img, f"sum {total:.1f} ms  ->  {1000 / total:.1f} fps", cx, cy + 320, T.INK, T.S_BODY, bold=True)
        if p50s[-1][1] and p50s[-1][1] > 10:
            wd.text(img, "the loop waits for the camera or the window", cx, cy + 344, T.WARN, T.S_SMALL)
        # servo interval
        y = CONTENT_Y + 392
        ms = list(stats["servo_ms"])
        shz = stats["servo_hz"]
        cx, cy, cw = wd.panel(img, M, y, 1000, CONTENT_B - y, "SERVO INTERVAL",
                              f"target {1000 / 30:.1f} ms   {wd.fmt(shz, 2)} Hz")
        wd.sparkline(img, cx, cy + 12, cw, CONTENT_B - cy - 56, ms, lo=0, hi=70, ref=1000 / 30)
        if ms:
            wd.text(img, f"p50 {np.percentile(ms, 50):.1f}   p95 {np.percentile(ms, 95):.1f}   "
                         f"max {max(ms):.1f} ms   SD {np.std(ms):.2f} ms", cx, CONTENT_B - 14, T.INK)
        # session
        x3 = M + 1000 + M
        cx, cy, cw = wd.panel(img, x3, y, W - x3 - M, CONTENT_B - y, "SESSION", self._session_id())
        counts = dict(self.bus.counts)
        drops = sum(self.bus.drop_counts().values())
        frames = self.bus.recent("frames")
        tracked = (sum(1 for f in frames if f.tracking) / len(frames) * 100) if frames else None
        rows = [("time", f"{(_ns() - self.t0_ns) / 1e9:.0f} s"), ("frames", str(counts.get("frames", 0))),
                ("tracking (recent)", wd.fmt(tracked, 0, " %")), ("servo commands", str(counts.get("servo", 0))),
                ("controller reports", str(counts.get("robot_fast", 0) + counts.get("robot_rich", 0))),
                ("halts", str(getattr(self.robot, "halt_id", 0) if self.robot else 0)),
                ("re-enables", str(self._kind_counts.get("reenable", 0))),
                ("dropped records", str(drops))]
        for i, (k, v) in enumerate(rows):
            wd.row(img, cx, cy + 28 + i * 26, cw, k, v, T.WARN if k == "dropped records" and drops else T.INK)

    def _view_log(self, img, image, live, state, level):
        x, w = M, 1060
        lines = self._log_lines(32)
        cx, cy, cw = wd.panel(img, x, CONTENT_Y, w, CONTENT_B - CONTENT_Y, "LOG",
                              "events and console, newest at the bottom")
        for i, (t_ns, source, line, color) in enumerate(lines):
            yy = cy + 22 + i * 23
            rel = (t_ns - self.t0_ns) / 1e9
            wd.text(img, f"{rel:8.2f}", cx, yy, T.INK_DIM, T.S_SMALL)
            wd.text(img, "evt" if source == "event" else "con", cx + 70, yy, T.TEC_BLUE, T.S_SMALL)
            wd.text(img, line[:128], cx + 110, yy, color, T.S_SMALL)
        x2 = x + w + M
        self._camera(img, image, x2, CONTENT_Y, W - x2 - M, 24 + 396, "mini")
        y = CONTENT_Y + 428
        cx, cy, cw = wd.panel(img, x2, y, W - x2 - M, CONTENT_B - y, "COUNTS", "since start")
        kinds = sorted(self._kind_counts.items(), key=lambda kv: -kv[1])[:12]
        for i, (k, v) in enumerate(kinds):
            wd.row(img, cx, cy + 24 + i * 22, cw, k, str(v), T.ALARM if k in ("halted", "error") else T.INK)

    def _view_sim(self, img, image, live, state, level):
        x, w = M, 1040
        cx, cy, cw = wd.panel(img, x, CONTENT_Y, w, CONTENT_B - CONTENT_Y, "SCENE",
                              "MuJoCo physics   scene camera")
        frame = self.sim.renderer.frame()
        if frame is not None:
            wd.paste_fit(img, frame, x + 1, cy + 1, w - 2, CONTENT_B - cy - 2, bg=T.PANEL_ALT)
        else:
            error = getattr(self.sim.renderer, "error", None)
            msg = f"render unavailable: {error}" if error else "starting the renderer..."
            wd.text(img, msg[:110], cx, cy + 40, T.WARN if error else T.INK_DIM)
            wd.text(img, "the simulation and the arm keep running", cx, cy + 64, T.INK_MUTED)
        x2 = x + w + M
        w2 = W - x2 - M
        self._camera(img, image, x2, CONTENT_Y, w2, 24 + 300, "operator")
        y = CONTENT_Y + 24 + 300 + 8
        st = self.sim.status()
        contact = st.get("contact_n") or 0.0
        cx, cy, cw = wd.panel(img, x2, y, w2, 230, "SIMULATION",
                              f"{st.get('tool', '')}   seed {st.get('seed')}")
        rows = [("contact force", f"{contact:.1f} N", T.WARN if contact > 30.0 else T.INK),
                ("tool", "ON" if st.get("tool_on") else "off", T.INK),
                ("part in bin", "YES" if st.get("part_in_bin") else "no", T.INK),
                ("simulated time", f"{st.get('sim_time_s', 0.0):.1f} s", T.INK)]
        for i, (k, v, c) in enumerate(rows):
            wd.row(img, cx, cy + 28 + i * 26, cw, k, v, c)
        wd.text(img, "R  reset the scene (when halted or stopped)", cx, cy + 148, T.INK_MUTED)
        wd.text(img, "X  emergency stop (practise HALTED, then E, Y)", cx, cy + 172, T.INK_MUTED)
        y += 238
        self._system(img, x2, y, w2, CONTENT_B - y, state, level)

    def _view_connections(self, img, image, live, state, level):
        x, w = M, 1000
        cx, cy, cw = wd.panel(img, x, CONTENT_Y, w, CONTENT_B - CONTENT_Y, "CONNECTIONS")
        y = cy + 30
        for name, detail, st in self._connections(live):
            wd.status_dot(img, cx + 6, y - 5, st)
            wd.text(img, name, cx + 24, y, T.INK, T.S_BODY, bold=True)
            wd.text(img, detail, cx + 250, y, T.INK_MUTED if st == "ok" else (
                T.WARN if st == "warn" else T.ALARM if st == "alarm" else T.INK_DIM))
            y += 46
        x2 = x + w + M
        self._camera(img, image, x2, CONTENT_Y, W - x2 - M, 24 + 440, "mini")
        y = CONTENT_Y + 24 + 440 + 8
        cx, cy, cw = wd.panel(img, x2, y, W - x2 - M, CONTENT_B - y, "SAFETY")
        for i, line in enumerate(SAFETY_NOTES):
            wd.text(img, line, cx, cy + 26 + i * 24, T.INK if i == 0 else T.INK_MUTED)

    def _connections(self, live):
        out = []
        st = self.bus.snapshot_state()
        robot = self.robot
        if robot is None:
            out.append(("robot", "dry run: no connection (tracking only)", "off"))
        else:
            connected = getattr(robot, "arm", None) is not None
            fw = st.get("robot_firmware") or "?"
            sim = st.get("robot_is_simulation")
            kind = "simulator" if sim else ("real Lite 6" if sim is not None else "Lite 6")
            ip = getattr(robot, "ip", self.ip)
            out.append(("robot", f"{ip}   {kind}   firmware {fw}", "ok" if connected else "warn"))
            shz = self._timing()["servo_hz"]
            level = "ok" if shz and shz > 27 else ("warn" if shz else "off")
            out.append(("servo commands", f"{wd.fmt(shz, 1)} Hz   status {getattr(robot, 'status', '?')}",
                        level))
        observer = getattr(self.telemetry, "observer", None)
        if observer is not None:
            readers = {r.port: r for r in getattr(observer, "readers", [])}
            fast = _rate_hz([r.t_recv_ns for r in self.bus.recent("robot_fast")])
            rich = _rate_hz([r.t_recv_ns for r in self.bus.recent("robot_rich")], window_s=5.0)
            for port, hz, nominal in ((30003, fast, 100), (30002, rich, 5)):
                r = readers.get(port)
                extra = f"   {r.packets} packets   {r.reconnects} reconnects   {r.truncated} cut" if r else ""
                level = "ok" if hz and hz > 0.8 * nominal else ("warn" if hz else "off")
                out.append((f"reports {port}", f"{wd.fmt(hz, 1)} Hz (nominal {nominal}){extra}", level))
            if not readers:
                out.append(("reports", f"backend {observer.backend}", "ok"))
        elif robot is not None:
            out.append(("reports", "observer not attached", "off"))
        src = self.source_info
        loop = self._timing()["loop_hz"]
        out.append(("camera", f"{src.get('kind', 'camera')} {src.get('source', '')}   "
                              f"{src.get('width', '?')}x{src.get('height', '?')}   "
                              f"{wd.fmt(np.median(loop) if len(loop) else None)} fps measured",
                    "ok" if len(loop) else "warn"))
        session = getattr(self.telemetry, "session", None)
        writer = getattr(self.telemetry, "writer", None)
        if session is not None:
            drops = sum(self.bus.drop_counts().values())
            err = getattr(writer, "error", None)
            out.append(("recording", f"{session.path}", "alarm" if err else ("warn" if drops else "ok")))
            out.append(("writer", f"queue {self.bus.queue.qsize() if self.bus.queue else 0}   "
                                  f"drops {drops}" + (f"   error {err}" if err else ""),
                        "alarm" if err else ("warn" if drops else "ok")))
        else:
            out.append(("recording", "off   (start with --record to save a session)", "off"))
        lines = len(self.console.recent()) if self.console is not None else 0
        out.append(("console", f"{lines} lines kept for the log view", "ok" if self.console else "off"))
        return out

    def _session_id(self):
        session = getattr(self.telemetry, "session", None)
        return session.path.name if session is not None else "not recording"


def _trail_points(trail, a, b, lo, hi, x, y, w, h):
    if not trail:
        return np.empty((0, 2), np.int32)
    p = np.asarray([(q or [None] * 3)[:3] for q in trail], dtype=float)
    p = p[np.all(np.isfinite(p), axis=1)]
    u = (p[:, a] - lo[a]) / (hi[a] - lo[a])
    v = (p[:, b] - lo[b]) / (hi[b] - lo[b])
    return np.stack([x + u * (w - 1), y + h - 1 - v * (h - 1)], axis=1).astype(np.int32)


def _detail(detail_json):
    try:
        d = json.loads(detail_json or "{}")
    except ValueError:
        return detail_json
    return "  ".join(f"{k}={v}" for k, v in d.items())


def live_values(fps, tracking, vis, commanded, target, grip, gesture, lock_axis, gripper_closed,
                orientation, clutch):
    """This frame's values for render(), built by sim_bridge.run()."""
    return {"fps": fps, "tracking": tracking, "vis": vis,
            "commanded": None if commanded is None else [float(v) for v in commanded],
            "target": None if target is None else [float(v) for v in target], "grip": grip,
            "gesture": gesture, "lock_axis": lock_axis, "gripper_closed": gripper_closed,
            "orientation": None if orientation is None else [float(v) for v in orientation],
            "clutch": clutch}

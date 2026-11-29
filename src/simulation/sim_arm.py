"""SimArm: the subset of xarm.wrapper.XArmAPI the bridge uses, on a MuJoCo Lite 6.

Units at the boundary are the SDK's with is_radian=False: mm and degrees, roll-pitch-yaw Z-Y-X.
Return values follow the SDK: 0 on success, (code, value) tuples for reads.

Two ways to advance time:
- manual (`realtime=False`): nothing moves until `step(n)` is called (agents, tests);
- real time (`realtime=True`): a daemon thread steps the physics paced to wall time (the bridge).
Every access to the MuJoCo data goes through `self.lock`.

SimArm never opens a socket.
"""
import threading
import time
from collections import deque

import mujoco
import numpy as np

from simulation.ik import matrix_to_rpy, solve_ik
from simulation.model import build_model

MAX_JOINT_SPEED_DEG_S = 180.0
ARRIVE_MM = 0.5
WAIT_TIMEOUT_S = 10.0
PART_SPAWN_MM = np.array([250.0, -60.0])
PART_SPAWN_HALF_MM = 30.0
PART_HALF_MM = 15.0
BIN_INNER_HALF_MM = 56.0
BIN_RIM_MM = 43.0

# SDK codes the bridge can see
CODE_OK, CODE_ERROR, CODE_NOT_READY = 0, 1, 9
# controller error codes the simulation raises (telemetry/codes.py has the labels)
ERR_COLLISION, ERR_SELF_COLLISION, ERR_JOINT_LIMIT, ERR_OTHER = 31, 22, 23, 29
COLLISION_THRESHOLD_N = 60.0
QUIET_FRACTION, QUIET_S = 0.2, 0.2      # "the contact is gone": < 20 % of the threshold for 0.2 s
JOINT_LIMIT_MARGIN_DEG = 0.1
FAULT_CHECK_HZ = 100
REBOUND_MM = 5.0                         # like the xArm's collision rebound
_BAD_STATE = ("mjWARN_BADQPOS", "mjWARN_BADQVEL", "mjWARN_BADQACC")
STATE_MOVING, STATE_READY, STATE_PAUSED, STATE_STOPPED = 1, 2, 3, 4


class SimArm:
    version = "mujoco-4.0.1 lite6"
    is_simulation_robot = True
    default_is_radian = False

    def __init__(self, tool="suction", seed=0, realtime=False, physics_hz=500, report_hz=30):
        self.sm = build_model(tool=tool)
        self.model = self.sm.model
        self.model.opt.timestep = 1.0 / physics_hz
        # MuJoCo would reset the whole state on a non-finite value (arm to zero pose, time to 0)
        # and count it once; SimArm restores the last finite state itself and latches C29.
        self.model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_AUTORESET)
        self.physics_hz = int(physics_hz)
        self.report_every = max(1, int(round(physics_hz / report_hz)))
        self.data = mujoco.MjData(self.model)
        self.lock = threading.RLock()
        self.realtime = realtime
        self.connected = True
        self.error_code = 0
        self.warn_code = 0
        self.state = STATE_STOPPED
        self.mode = 0
        self.enabled = True
        self.outputs = [0, 0]
        self._callbacks = []
        self._step_count = 0
        self._motion = None        # iterator of joint targets for blocking moves
        self._servo_q = None       # joint target from the last servo command
        self._hold_q = None
        self._thread = None
        self.thread_error = None
        self._stop = threading.Event()
        # every accepted servo command with the state just before it (human demonstrations)
        self.command_log = deque(maxlen=4096)
        self.command_seq = 0
        self.collision_threshold_n = COLLISION_THRESHOLD_N
        self.fault_hold_qpos = None
        self._quiet_since = None
        self._check_every = max(1, self.physics_hz // FAULT_CHECK_HZ)
        self._part_geoms = frozenset(g for g in range(self.model.ngeom)
                                     if self.model.geom_bodyid[g] == self.sm.part_body)
        self._limits = self.model.jnt_range[list(self.sm.arm_joint_ids)].copy()
        self._bad_warnings = [int(getattr(mujoco.mjtWarning, w)) for w in _BAD_STATE]
        self.reset(seed)
        if realtime:
            self._start_thread()

    # -- time ---------------------------------------------------------------------------------
    @property
    def sim_time_s(self):
        return float(self.data.time)

    def step(self, n=1):
        with self.lock:
            for _ in range(int(n)):
                self._control()
                d = self.data
                if np.all(np.isfinite(d.qpos)):
                    self._last_finite = (d.qpos.copy(), d.act.copy(), d.ctrl.copy(), float(d.time))
                bad_before = self._bad_count()
                mujoco.mj_step(self.model, self.data)
                self._step_count += 1
                # MuJoCo resets the data itself on a non-finite state and counts a warning
                unstable = self._bad_count() != bad_before or not (
                    np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel)))
                if unstable:
                    self._restore_finite()
                    self._fault(ERR_OTHER, rebound=False)
                elif self._step_count % self._check_every == 0:
                    self._check_faults()
                if self._step_count % self.report_every == 0:
                    self._report()

    # -- faults -------------------------------------------------------------------------------
    def _check_faults(self):
        force = self.robot_contact_force()
        if force < QUIET_FRACTION * self.collision_threshold_n:
            if self._quiet_since is None:
                self._quiet_since = self.sim_time_s
        else:
            self._quiet_since = None
        if self.error_code:
            return
        if force > self.collision_threshold_n:
            self._fault(ERR_COLLISION)
            return
        if self.robot_self_contact_force() > self.collision_threshold_n:
            self._fault(ERR_SELF_COLLISION, rebound=False)
            return
        if self._at_joint_limit():
            self._fault(ERR_JOINT_LIMIT)

    def _at_joint_limit(self):
        q = self._arm_q()
        margin = np.radians(JOINT_LIMIT_MARGIN_DEG)
        if np.any(q < self._limits[:, 0] + margin) or np.any(q > self._limits[:, 1] - margin):
            return True
        d = self.data
        arm = set(self.sm.arm_joint_ids)
        limit = int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT)
        return any(d.efc_type[i] == limit and d.efc_id[i] in arm for i in range(d.nefc))

    def _bad_count(self):
        return sum(int(self.data.warning[w].number) for w in self._bad_warnings)

    def _fault(self, code, rebound=True):
        """Like the controller: latch the error and stop. A collision also backs the TCP off by
        REBOUND_MM along the contact normal, so the arm stops pressing (holding the exact
        measured pose would keep the penetration force)."""
        self.error_code = code
        self.state = STATE_STOPPED
        self._motion = None
        self._servo_q = None
        q = self._arm_q()
        away = self._away_from_contacts() if rebound and code == ERR_COLLISION else None
        if away is not None:
            pos, R = self.data.site_xpos[self.sm.tcp_site] * 1000.0, self.data.site_xmat[self.sm.tcp_site].reshape(3, 3)
            result = solve_ik(self.sm, self.data, pos + away * REBOUND_MM, matrix_to_rpy(R), q, max_iter=20)
            q = result.q_rad
        self._hold_q = q
        self.data.ctrl[:6] = q
        self.fault_hold_qpos = q.copy()

    def _away_from_contacts(self):
        """Unit vector pushing the robot out of its contacts (force-weighted), or None."""
        f = np.zeros(6)
        total = np.zeros(3)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            robot1, robot2 = c.geom1 in self.sm.robot_geom_ids, c.geom2 in self.sm.robot_geom_ids
            if robot1 == robot2:
                continue
            other = c.geom2 if robot1 else c.geom1
            if other in self._part_geoms:
                continue
            mujoco.mj_contactForce(self.model, self.data, i, f)
            normal = c.frame[:3]              # points from geom1 to geom2
            total += (-normal if robot1 else normal) * abs(f[0])
        n = np.linalg.norm(total)
        return total / n if n > 1e-9 else None

    def _restore_finite(self):
        last = getattr(self, "_last_finite", None)
        if last is None:
            mujoco.mj_resetData(self.model, self.data)
        else:
            qpos, act, ctrl, t = last
            self.data.qpos[:] = qpos
            self.data.act[:] = act
            self.data.ctrl[:] = ctrl
            self.data.time = t
        self.data.qvel[:] = 0.0
        self.data.qacc_warmstart[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def contact_is_gone(self):
        with self.lock:
            if self.robot_contact_force() >= QUIET_FRACTION * self.collision_threshold_n:
                self._quiet_since = None
                return False
            return self._quiet_since is not None and self.sim_time_s - self._quiet_since >= QUIET_S

    def _start_thread(self):
        self._thread = threading.Thread(target=self._run_realtime, name="sim-physics", daemon=True)
        self._thread.start()

    def _run_realtime(self):
        """Step the physics paced to wall time, in 10 ms chunks; never try to catch up more than
        0.1 s (a stalled host slows the simulation instead of making it jump)."""
        chunk = max(1, self.physics_hz // 100)
        dt = chunk / self.physics_hz
        next_t = time.perf_counter()
        try:
            while not self._stop.is_set():
                self.step(chunk)
                next_t += dt
                now = time.perf_counter()
                if next_t < now - 0.1:
                    next_t = now
                time.sleep(max(0.0, next_t - now))
        except Exception as exc:  # never die silently with commands still being accepted
            self.thread_error = repr(exc)
            print(f"[sim] physics thread stopped: {exc!r}", flush=True)
            with self.lock:
                self._fault(ERR_OTHER, rebound=False)

    def _wait(self, done, timeout_s=WAIT_TIMEOUT_S):
        """Advance (manual) or sleep (real time) until done() or timeout. True if done."""
        limit = self.sim_time_s + timeout_s
        wall_limit = time.monotonic() + timeout_s + 1.0   # in case the physics stopped advancing
        while not done():
            if self.sim_time_s >= limit or time.monotonic() > wall_limit:
                return False
            if self.realtime:
                time.sleep(0.005)
            else:
                self.step(10)
        return True

    # -- control ------------------------------------------------------------------------------
    def _arm_q(self):
        return self.data.qpos[self.sm.arm_qpos_adr].copy()

    def _control(self):
        d = self.data
        if self._motion is not None:
            try:
                d.ctrl[:6] = next(self._motion)
            except StopIteration:
                self._motion = None
                self._hold_q = d.ctrl[:6].copy()   # stay where the move ended
        elif self._servo_q is not None and self.state in (STATE_MOVING, STATE_READY):
            max_dq = np.radians(MAX_JOINT_SPEED_DEG_S) * self.model.opt.timestep
            d.ctrl[:6] = d.ctrl[:6] + np.clip(self._servo_q - d.ctrl[:6], -max_dq, max_dq)
        elif self._hold_q is not None:
            d.ctrl[:6] = self._hold_q
        if self.sm.tool_actuator >= 0:
            d.ctrl[self.sm.tool_actuator] = self._tool_ctrl()

    def _tool_ctrl(self):
        o0, o1 = self.outputs
        if self.sm.tool == "suction":
            return 1.0 if o1 else 0.0
        if o1 and not o0:
            return 10.0    # close (positive force closes the Menagerie fingers)
        if o0 and not o1:
            return -10.0   # open
        return 0.0

    def _ready_for_motion(self):
        if self.error_code:
            return CODE_ERROR
        if self.state in (STATE_STOPPED, STATE_PAUSED) or not self.enabled:
            return CODE_NOT_READY
        return CODE_OK

    def _ik(self, pos_mm, rpy_deg, q0=None):
        q0 = self.data.ctrl[:6].copy() if q0 is None else q0
        return solve_ik(self.sm, self.data, pos_mm, rpy_deg, q0, max_iter=30)

    def _joint_path(self, q_goal, speed_deg_s):
        q0 = self.data.ctrl[:6].copy()
        span = float(np.max(np.abs(q_goal - q0)))
        steps = max(1, int(np.degrees(span) / max(speed_deg_s, 1e-3) * self.physics_hz))
        for k in range(1, steps + 1):
            yield q0 + (q_goal - q0) * k / steps
        # a short settle so the actuators catch up before "arrived"
        for _ in range(int(0.1 * self.physics_hz)):
            yield q_goal

    def _cartesian_path(self, pos_mm, rpy_deg, speed_mm_s):
        _, start = self.get_position()
        p0, p1 = np.asarray(start[:3], float), np.asarray(pos_mm, float)
        steps = max(1, int(np.linalg.norm(p1 - p0) / max(speed_mm_s, 1e-3) * self.physics_hz))
        q = self.data.ctrl[:6].copy()
        stride = max(1, self.physics_hz // 100)  # IK every 10 ms, hold in between
        for k in range(1, steps + 1):
            if k % stride == 0 or k == steps:
                q = self._ik(p0 + (p1 - p0) * k / steps, rpy_deg, q).q_rad
            yield q
        for _ in range(int(0.1 * self.physics_hz)):
            yield q

    def _start_motion(self, path):
        """Caller holds self.lock and has checked _ready_for_motion()."""
        self._servo_q = None
        self._motion = path
        self.state = STATE_MOVING

    def _await(self, wait, target_pos_mm=None, target_q=None):
        if not wait:
            return CODE_OK

        def arrived():
            with self.lock:
                if self._motion is not None:
                    return False
                if target_q is not None:
                    return bool(np.max(np.abs(self._arm_q() - target_q)) < np.radians(0.2))
                _, pose = self.get_position()
                return np.linalg.norm(np.asarray(pose[:3]) - target_pos_mm) < ARRIVE_MM

        ok = self._wait(arrived)
        with self.lock:
            self._hold_q = self.data.ctrl[:6].copy()
            self.state = STATE_READY
        return CODE_OK if ok else CODE_ERROR

    # -- XArmAPI surface ----------------------------------------------------------------------
    def clean_error(self):
        """Clears the error, except a collision whose contact is still there (it comes back on
        the real arm too); the call itself succeeds, as in the SDK."""
        with self.lock:
            if self.error_code == ERR_COLLISION and not self.contact_is_gone():
                return CODE_OK
            self.error_code = 0
        return CODE_OK

    def clean_warn(self):
        with self.lock:
            self.warn_code = 0
        return CODE_OK

    def motion_enable(self, enable=True, servo_id=None):
        with self.lock:
            self.enabled = bool(enable)
        return CODE_OK

    def set_mode(self, mode=0):
        with self.lock:
            self.mode = int(mode)
        return CODE_OK

    def set_state(self, state=0):
        with self.lock:
            if state == 0:
                if self.error_code:
                    return CODE_ERROR
                self.state = STATE_READY
            elif state == 3:
                self.state = STATE_PAUSED
            elif state == 4:
                self.state = STATE_STOPPED
                self._motion = None
                self._servo_q = None
                self._hold_q = self._arm_q()   # stop where the arm is
            return CODE_OK

    def move_gohome(self, speed=None, mvacc=None, mvtime=None, is_radian=None, wait=False, **kw):
        q_home = np.radians(self.sm.home_qpos_deg)
        with self.lock:  # check and start under one lock: a fault in between cannot be undone
            code = self._ready_for_motion()
            if code:
                return code
            self._start_motion(self._joint_path(q_home, speed or 30.0))
        return self._await(wait, target_q=q_home)

    def get_position(self, is_radian=None):
        with self.lock:
            pos = self.data.site_xpos[self.sm.tcp_site] * 1000.0
            rpy = matrix_to_rpy(self.data.site_xmat[self.sm.tcp_site].reshape(3, 3))
        if is_radian:
            rpy = np.radians(rpy)
        return 0, [float(v) for v in (*pos, *rpy)]

    def set_position(self, x=None, y=None, z=None, roll=None, pitch=None, yaw=None, radius=None,
                     speed=None, mvacc=None, mvtime=None, relative=False, is_radian=None,
                     wait=False, **kw):
        with self.lock:  # check and start under one lock: a fault in between cannot be undone
            code = self._ready_for_motion()
            if code:
                return code
            _, cur = self.get_position()
            target = [cur[i] if v is None else float(v) for i, v in enumerate((x, y, z, roll, pitch, yaw))]
            if is_radian:
                target[3:] = list(np.degrees(target[3:]))
            self._start_motion(self._cartesian_path(target[:3], target[3:], speed or 100.0))
        return self._await(wait, target_pos_mm=np.asarray(target[:3]))

    def set_servo_cartesian(self, mvpose, speed=None, mvacc=None, mvtime=0, is_radian=None,
                            is_tool_coord=False, **kw):
        pose = [float(v) for v in mvpose[:6]]
        if is_radian:
            pose[3:] = list(np.degrees(pose[3:]))
        with self.lock:  # check and accept under one lock: a fault in between cannot be undone
            code = self._ready_for_motion()
            if code:
                return code
            self._log_command(pose)
            q0 = self._servo_q if self._servo_q is not None else self.data.ctrl[:6].copy()
            result = self._ik(pose[:3], pose[3:], q0)
            self._motion = None
            self._servo_q = result.q_rad   # closest reachable if not converged
            self.state = STATE_MOVING
        return CODE_OK

    def _log_command(self, pose):
        """Caller holds self.lock. One consistent snapshot: the state before this command."""
        _, tcp = self.get_position()
        prev = self.command_log[-1] if self.command_log else None
        self.command_seq += 1
        self.command_log.append({
            "seq": self.command_seq, "t": self.sim_time_s, "pose": list(pose), "tcp": tcp,
            "prev_pose": prev["pose"] if prev else None, "prev_t": prev["t"] if prev else None,
            "joints": np.degrees(self._arm_q()), "tool": 1.0 if self.outputs[1] else 0.0,
            "part_pos": (self.data.xpos[self.sm.part_body] * 1000.0).copy(),
            "part_quat": self.data.xquat[self.sm.part_body].copy()})

    def commands_since(self, seq):
        with self.lock:
            return [c for c in self.command_log if c["seq"] > seq]

    def get_err_warn_code(self, show=False, lang="en"):
        return 0, [int(self.error_code), int(self.warn_code)]

    def _set_outputs(self, o0, o1):
        with self.lock:
            self.outputs = [o0, o1]
        return CODE_OK

    def open_lite6_gripper(self, sync=True):
        return self._set_outputs(1, 0)

    def close_lite6_gripper(self, sync=True):
        return self._set_outputs(0, 1)

    def stop_lite6_gripper(self, sync=True):
        return self._set_outputs(0, 0)

    def get_tgpio_output_digital(self, ionum=None):
        with self.lock:
            return (CODE_ERROR if self.error_code else CODE_OK), [*self.outputs, 0, 0, 0]

    def register_report_callback(self, callback=None, **kw):
        with self.lock:
            if callback is not None and callback not in self._callbacks:
                self._callbacks.append(callback)
        return True

    def release_report_callback(self, callback=None):
        with self.lock:
            if callback in self._callbacks:
                self._callbacks.remove(callback)
        return True

    def emergency_stop(self):
        return self.set_state(4)

    def disconnect(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.connected = False
        return CODE_OK

    # -- reports ------------------------------------------------------------------------------
    def _report(self):
        if not self._callbacks:
            return
        _, pose = self.get_position()
        msg = {"cartesian": pose, "joints": [*np.degrees(self._arm_q()).tolist(), 0.0],
               "state": self.state, "cmdnum": 0, "error_code": int(self.error_code),
               "warn_code": int(self.warn_code), "mode": self.mode}
        for cb in list(self._callbacks):
            try:
                cb(msg)
            except Exception:  # like the SDK: a callback error never stops the controller
                pass

    # -- scene (sim only) ---------------------------------------------------------------------
    def reset(self, seed=None):
        with self.lock:
            if seed is not None:
                self.seed = int(seed)
            rng = np.random.default_rng(self.seed)
            mujoco.mj_resetData(self.model, self.data)
            self.error_code = 0
            self.fault_hold_qpos = None
            self._quiet_since = None
            q_home = np.radians(self.sm.home_qpos_deg)
            self.data.qpos[self.sm.arm_qpos_adr] = q_home
            self.data.ctrl[:6] = q_home
            self._hold_q = q_home.copy()
            self._motion = None
            self._servo_q = None
            self.command_log.clear()   # those commands belong to the previous scene
            xy = PART_SPAWN_MM + rng.uniform(-PART_SPAWN_HALF_MM, PART_SPAWN_HALF_MM, 2)
            self._set_part(np.array([xy[0], xy[1], 90.0 + PART_HALF_MM + 1.0]))
            mujoco.mj_forward(self.model, self.data)

    def _set_part(self, pos_mm, quat=(1.0, 0.0, 0.0, 0.0)):
        adr = self.model.jnt_qposadr[self.sm.part_joint]
        dadr = self.model.jnt_dofadr[self.sm.part_joint]
        self.data.qpos[adr:adr + 3] = np.asarray(pos_mm, float) / 1000.0
        self.data.qpos[adr + 3:adr + 7] = quat
        self.data.qvel[dadr:dadr + 6] = 0.0

    def place_part(self, pos_mm):
        with self.lock:
            self._set_part(pos_mm)
            mujoco.mj_forward(self.model, self.data)

    def part_pose(self):
        with self.lock:
            return (self.data.xpos[self.sm.part_body] * 1000.0).copy(), self.data.xquat[self.sm.part_body].copy()

    def bin_centre_mm(self):
        with self.lock:
            return (self.data.xpos[self.sm.bin_body] * 1000.0).copy()

    def part_in_bin(self):
        part, _ = self.part_pose()
        b = self.bin_centre_mm()
        inside = np.all(np.abs(part[:2] - b[:2]) <= BIN_INNER_HALF_MM - PART_HALF_MM)
        return bool(inside and b[2] < part[2] < b[2] + BIN_RIM_MM)

    def robot_self_contact_force(self):
        """Total normal force (N) between two robot or tool geoms (MuJoCo already ignores
        parent-child pairs)."""
        with self.lock:
            total = 0.0
            f = np.zeros(6)
            for i in range(self.data.ncon):
                c = self.data.contact[i]
                if c.geom1 in self.sm.robot_geom_ids and c.geom2 in self.sm.robot_geom_ids:
                    mujoco.mj_contactForce(self.model, self.data, i, f)
                    total += abs(f[0])
            return float(total)

    def robot_contact_force(self):
        """Total normal force (N) on robot or tool geoms from anything but the part."""
        with self.lock:
            total = 0.0
            f = np.zeros(6)
            part_geoms = self._part_geoms
            for i in range(self.data.ncon):
                c = self.data.contact[i]
                robot = c.geom1 in self.sm.robot_geom_ids, c.geom2 in self.sm.robot_geom_ids
                if not any(robot) or all(robot):
                    continue
                other = c.geom2 if robot[0] else c.geom1
                if other in part_geoms:
                    continue
                mujoco.mj_contactForce(self.model, self.data, i, f)
                total += abs(f[0])
            return float(total)

"""Lite6PickEnv: pick the part from the platform and drop it in the bin, for learning agents.

Plain Python, Gymnasium conventions without the dependency:
    obs = env.reset(seed)
    obs, reward, terminated, truncated, info = env.step([dx_mm, dy_mm, dz_mm, tool])

The action is what single-hand teleoperation produces: a TCP step (clipped to the bridge's
8 mm, kept inside the bridge's workspace box), orientation fixed tool-down, and the tool on
(> 0.5) or off. It drives the same SimArm the bridge uses, so a fault (C31, ...) ends the
episode as a failure. Headless and deterministic: same seed and actions, same observations.
"""
import mujoco
import numpy as np

from simulation.ik import solve_ik
from simulation.model import BOX_CENTER_MM, BOX_HALF_MM
from simulation.sim_arm import SimArm

MAX_STEP_MM = 8.0  # same as sim_bridge.MAX_STEP_MM
DOWN = (180.0, 0.0, 0.0)


class Lite6PickEnv:
    def __init__(self, seed=0, tool="suction", image_size=(96, 96), control_hz=30, max_seconds=20.0):
        self.arm = SimArm(tool=tool, seed=seed, realtime=False)
        self.substeps = max(1, int(round(self.arm.physics_hz / control_hz)))
        self.max_seconds = float(max_seconds)
        self.image_size = image_size
        self._renderer = None
        if image_size is not None:
            h, w = image_size
            self._renderer = mujoco.Renderer(self.arm.model, h, w)  # raises without OpenGL
        self.target_mm = BOX_CENTER_MM.copy()
        self.start_target_mm = self.target_mm.copy()
        self.tool_on = False
        self._t0 = 0.0

    # -- episode ------------------------------------------------------------------------------
    def reset(self, seed=None):
        arm = self.arm
        arm.reset(seed)
        with arm.lock:
            q = solve_ik(arm.sm, arm.data, BOX_CENTER_MM, DOWN, np.radians(arm.sm.home_qpos_deg),
                         max_iter=100).q_rad
            arm.data.qpos[arm.sm.arm_qpos_adr] = q
            arm.data.ctrl[:6] = q
            arm._hold_q = q.copy()
            mujoco.mj_forward(arm.model, arm.data)
        for call in (arm.clean_error, arm.clean_warn, lambda: arm.motion_enable(enable=True),
                     lambda: arm.set_mode(1), lambda: arm.set_state(0)):
            call()
        if arm.sm.tool == "gripper":
            arm.open_lite6_gripper()   # the fingers start closed (22 mm), narrower than the part
        else:
            arm.stop_lite6_gripper()
        self.target_mm = BOX_CENTER_MM.copy()
        self.start_target_mm = self.target_mm.copy()
        self.tool_on = False
        self._t0 = arm.sim_time_s
        return self._obs()

    def step(self, action):
        a = np.asarray(action, dtype=float)
        delta = np.clip(a[:3], -MAX_STEP_MM, MAX_STEP_MM)
        lo, hi = BOX_CENTER_MM - BOX_HALF_MM, BOX_CENTER_MM + BOX_HALF_MM
        self.target_mm = np.clip(self.target_mm + delta, lo, hi)
        self._set_tool(bool(a[3] > 0.5))
        arm = self.arm
        arm.set_servo_cartesian([*self.target_mm, *DOWN])
        arm.step(self.substeps)
        fault = int(arm.error_code)
        success = bool(not fault and not self.tool_on and arm.part_in_bin())
        terminated = success or fault != 0
        truncated = not terminated and arm.sim_time_s - self._t0 >= self.max_seconds - 1e-9
        info = {"success": success, "fault": fault, "sim_time_s": arm.sim_time_s - self._t0}
        return self._obs(), 1.0 if success else 0.0, terminated, truncated, info

    def _set_tool(self, on):
        if on == self.tool_on:
            return
        self.tool_on = on
        if on:
            self.arm.close_lite6_gripper()
        elif self.arm.sm.tool == "gripper":
            self.arm.open_lite6_gripper()   # release
        else:
            self.arm.stop_lite6_gripper()   # suction off

    # -- observation --------------------------------------------------------------------------
    def _obs(self):
        arm = self.arm
        _, tcp = arm.get_position()
        part, quat = arm.part_pose()
        obs = {"joints_deg": np.degrees(arm._arm_q()), "tcp": np.asarray(tcp, float),
               "tool": np.float64(1.0 if self.tool_on else 0.0),
               "part_pos_mm": part, "part_quat": quat}
        if self._renderer is not None:
            with arm.lock:
                self._renderer.update_scene(arm.data, camera="scene")
            obs["image"] = self._renderer.render().copy()
        return obs

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

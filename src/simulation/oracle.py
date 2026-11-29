"""A scripted policy that solves Lite6PickEnv from the true part pose.

It proves the environment loop works end to end, and its episodes are synthetic demonstrations
in the same action space a learning agent uses (TCP steps of at most 8 mm plus tool on/off).
"""
import numpy as np

from simulation.env import MAX_STEP_MM

SAFE_Z_MM = 210.0          # travel height, clears the bin rim with the part hanging
PART_HALF_MM = 15.0
RELEASE_ABOVE_RIM_MM = 45.0
ARRIVE_MM = 1.5
GRIP_STEPS = 12            # let suction / fingers settle
RELEASE_STEPS = 25


class OraclePolicy:
    def __init__(self, env):
        self.env = env
        self.reset()

    def reset(self):
        self.phase = "above_part"
        self.wait = 0
        self.grasp = None

    def _grasp_z(self, part):
        if self.env.arm.sm.tool == "suction":
            return part[2] + PART_HALF_MM - 1.0   # cup pressed lightly on the top face
        return part[2]                             # fingertips around the part centre

    def _toward(self, obs, goal, tool):
        delta = np.clip(np.asarray(goal, float) - self.env.target_mm, -MAX_STEP_MM, MAX_STEP_MM)
        arrived = np.linalg.norm(np.asarray(goal) - obs["tcp"][:3]) < ARRIVE_MM
        return np.array([*delta, tool]), arrived

    def act(self, obs):
        part = obs["part_pos_mm"]
        bin_centre = self.env.arm.bin_centre_mm()
        if self.phase == "above_part":
            self.grasp = part.copy()
            action, done = self._toward(obs, [part[0], part[1], SAFE_Z_MM], 0.0)
            if done:
                self.phase = "descend"
            return action
        if self.phase == "descend":
            action, done = self._toward(obs, [self.grasp[0], self.grasp[1], self._grasp_z(self.grasp)], 0.0)
            if done:
                self.phase, self.wait = "grip", GRIP_STEPS
            return action
        if self.phase == "grip":
            self.wait -= 1
            if self.wait <= 0:
                self.phase = "lift"
            return np.array([0.0, 0.0, 0.0, 1.0])
        if self.phase == "lift":
            action, done = self._toward(obs, [self.grasp[0], self.grasp[1], SAFE_Z_MM], 1.0)
            if done:
                self.phase = "above_bin"
            return action
        if self.phase == "above_bin":
            action, done = self._toward(obs, [bin_centre[0], bin_centre[1], SAFE_Z_MM], 1.0)
            if done:
                self.phase = "descend_bin"
            return action
        if self.phase == "descend_bin":
            z = bin_centre[2] + 43.0 + RELEASE_ABOVE_RIM_MM
            action, done = self._toward(obs, [bin_centre[0], bin_centre[1], z], 1.0)
            if done:
                self.phase, self.wait = "release", RELEASE_STEPS
            return action
        if self.phase == "release":
            self.wait -= 1
            if self.wait <= 0:
                self.phase = "retreat"
            return np.array([0.0, 0.0, 0.0, 0.0])
        action, _ = self._toward(obs, [bin_centre[0], bin_centre[1], SAFE_Z_MM], 0.0)
        return action


def run_episode(env, policy, seed, on_step=None, max_steps=2000):
    """Run one episode; on_step(obs, action, info) is called for every step (recording)."""
    obs = env.reset(seed=seed)
    policy.reset()
    info = {"success": False, "fault": 0}
    for _ in range(max_steps):
        action = policy.act(obs)
        next_obs, _, terminated, truncated, info = env.step(action)
        if on_step is not None:
            on_step(obs, action, info)
        obs = next_obs
        if terminated or truncated:
            break
    return {"success": bool(info["success"]), "fault": int(info["fault"]), "seed": seed,
            "sim_time_s": float(info.get("sim_time_s", 0.0))}

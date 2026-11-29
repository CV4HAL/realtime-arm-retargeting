"""Episode files for demonstrations (oracle or human), one .npz per episode.

Arrays, one row per control step (row t = the observation before action t, and the absolute
command that action t produced): t, joints (deg), tcp (mm/deg), command (absolute TCP pose sent),
tool (0/1), part_pos (mm), part_quat, images (N, H, W, 3) uint8 when recorded. `meta` is a JSON
string with seed, tool, source ("oracle" | "human"), orientation_varies, success, start_command,
control_hz and the format version. Only scene-camera images are ever stored, never the operator.

`delta_actions(ep)` turns the commands back into the agent's action space, so human and oracle
episodes convert to the same dataset.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

FORMAT = "cv4hal-sim-episode-1"
IMAGE_SIZE = (96, 96)


class EpisodeRecorder:
    def __init__(self, root, meta):
        self.root = Path(root)
        self.meta = dict(meta)
        self.rows = {k: [] for k in ("t", "joints", "tcp", "command", "tool", "part_pos", "part_quat")}
        self.images = []

    def __len__(self):
        return len(self.rows["t"])

    def add(self, t_s, joints_deg, tcp, command_pose, tool_cmd, part_pos_mm, part_quat, image=None):
        for key, value in (("t", t_s), ("joints", joints_deg), ("tcp", tcp), ("command", command_pose),
                           ("tool", tool_cmd), ("part_pos", part_pos_mm), ("part_quat", part_quat)):
            self.rows[key].append(np.asarray(value, dtype=float))
        if image is not None:
            self.images.append(np.asarray(image, dtype=np.uint8))

    def close(self, success):
        """Write the file and return its path (None if nothing was recorded)."""
        if not len(self):
            return None
        self.root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%fZ")
        path = self.root / f"episode_{stamp}_{self.meta.get('seed', 'x')}.npz"
        meta = {**self.meta, "success": bool(success), "version": FORMAT, "steps": len(self)}
        arrays = {k: np.stack(v) for k, v in self.rows.items()}
        if self.images and len(self.images) == len(self):
            arrays["images"] = np.stack(self.images)
        np.savez_compressed(path, meta=np.array(json.dumps(meta)), **arrays)
        return path


def load_episode(path):
    with np.load(path) as f:
        ep = {k: f[k] for k in f.files if k != "meta"}
        ep["meta"] = json.loads(str(f["meta"]))
    return ep


def delta_actions(ep):
    """(N, 4) agent actions [dx, dy, dz, tool] from the absolute commands."""
    commands = np.asarray(ep["command"], float)[:, :3]
    start = np.asarray(ep["meta"]["start_command"], float)[:3]
    deltas = np.diff(np.vstack([start, commands]), axis=0)
    return np.column_stack([deltas, np.asarray(ep["tool"], float)])


def step_recorder(env, recorder):
    """run_episode(on_step=...) callback that records an env episode."""
    recorder.meta.setdefault("start_command", [*env.start_target_mm, 180.0, 0.0, 0.0])
    recorder.meta.setdefault("control_hz", env.arm.physics_hz / env.substeps)

    def on_step(obs, action, info):
        recorder.add(info["sim_time_s"], obs["joints_deg"], obs["tcp"],
                     [*env.target_mm, 180.0, 0.0, 0.0], 1.0 if env.tool_on else 0.0,
                     obs["part_pos_mm"], obs["part_quat"], obs.get("image"))

    return on_step


class HumanEpisodes:
    """Teleoperation episodes under --sim --record: an episode starts at connect or at an R
    reset and ends on success (part in the bin, tool off), on R, or on quit."""

    def __init__(self, root, link, renderer=None, meta=None):
        self.root = Path(root)
        self.link = link
        self.renderer = renderer
        self.meta = {"source": "human", **(meta or {})}
        self.recorder = None
        self.saved = []
        self.start()

    def start(self):
        arm = self.link.arm
        _, pose = arm.get_position()
        self.recorder = EpisodeRecorder(self.root, {**self.meta, "seed": getattr(arm, "seed", None),
                                                    "start_command": list(pose), "control_hz": None})

    def frame(self, tool_closed):
        if self.recorder is None:
            return
        import cv2

        link, arm = self.link, self.link.arm
        _, tcp = arm.get_position()
        part, quat = arm.part_pose()
        orientation = np.asarray(link.orientation, float) + np.asarray(link.orientation_command, float)
        image = None
        if self.renderer is not None and self.renderer.frame() is not None:
            image = cv2.resize(self.renderer.frame(), IMAGE_SIZE[::-1], interpolation=cv2.INTER_AREA)
        self.recorder.add(arm.sim_time_s, np.degrees(arm._arm_q()), tcp,
                          [*np.asarray(link.command, float), *orientation], 1.0 if tool_closed else 0.0,
                          part, quat, image)
        if not tool_closed and len(self.recorder) > 10 and arm.part_in_bin():
            self._finish(True)

    def on_reset(self):
        """Called by the SIM view's R: close what is open, start a new episode."""
        self._finish(False)
        self.start()

    def _finish(self, success):
        if self.recorder is not None:
            path = self.recorder.close(success)
            if path is not None:
                self.saved.append(path)
                print(f"[sim] episode saved ({'success' if success else 'ended'}): {path}", flush=True)
        self.recorder = None

    def close(self):
        self._finish(False)

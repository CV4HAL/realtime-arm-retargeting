"""Offscreen scene camera for the SIM view, and the handle the operator shell uses.

Rendering takes ~20 ms, so it runs in its own thread (which also owns the OpenGL context);
`frame()` only returns the latest image and never blocks the vision loop.
"""
import threading
import time

import mujoco
import numpy as np


class SceneRenderer:
    def __init__(self, arm, width=640, height=480, hz=15, camera="scene"):
        self.arm = arm
        self.width, self.height, self.period = width, height, 1.0 / hz
        self.camera = camera
        self.error = None
        self._frame = None
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name="sim-render", daemon=True)
        self.thread.start()

    def frame(self):
        return self._frame

    def _run(self):
        try:
            renderer = mujoco.Renderer(self.arm.model, self.height, self.width)
        except Exception as exc:  # no OpenGL context (remote desktop, headless CI, ...)
            self.error = f"{type(exc).__name__}: {exc}"
            return
        try:
            next_t = time.perf_counter()
            while not self._stop.is_set():
                with self.arm.lock:
                    renderer.update_scene(self.arm.data, camera=self.camera)
                rgb = renderer.render()
                self._frame = np.ascontiguousarray(rgb[:, :, ::-1])  # BGR for OpenCV
                next_t += self.period
                self._stop.wait(max(0.0, next_t - time.perf_counter()))
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
        finally:
            renderer.close()

    def close(self, timeout=2.0):
        self._stop.set()
        self.thread.join(timeout=timeout)


class SimHandle:
    """What the operator shell may do with the simulation: look, reset, stop."""

    def __init__(self, arm, renderer):
        self.arm = arm
        self.renderer = renderer
        self.on_reset = []   # callbacks after a reset (e.g. start a new recorded episode)

    def reset(self):
        self.arm.reset()
        for callback in self.on_reset:
            callback()

    def emergency_stop(self):
        self.arm.emergency_stop()

    def status(self):
        arm = self.arm
        return {"contact_n": arm.robot_contact_force(), "tool_on": bool(arm.outputs[1]),
                "part_in_bin": arm.part_in_bin(), "sim_time_s": arm.sim_time_s,
                "tool": arm.sm.tool, "seed": getattr(arm, "seed", None)}

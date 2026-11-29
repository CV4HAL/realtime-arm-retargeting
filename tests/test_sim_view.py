"""The SIM view of the operator shell and the offscreen scene renderer."""
import time

import numpy as np
import pytest

from ui import shell as sh
from ui import theme as T
from ui.demo import demo


class FakeRenderer:
    def __init__(self, image=None, error=None):
        self.image, self.error = image, error

    def frame(self):
        return self.image


class FakeSim:
    def __init__(self, renderer):
        self.renderer = renderer
        self.resets = 0
        self.stops = 0

    def reset(self):
        self.resets += 1

    def emergency_stop(self):
        self.stops += 1

    def status(self):
        return {"contact_n": 3.5, "tool_on": True, "part_in_bin": False, "sim_time_s": 12.3,
                "tool": "suction", "seed": 4}


SCENE = np.zeros((480, 640, 3), np.uint8)
SCENE[:, :] = (10, 200, 30)  # a colour nothing else in the shell uses


def shell_with_sim(state="ok", image=SCENE, error=None):
    shell, image_cam, live = demo(state)
    sim = FakeSim(FakeRenderer(image, error))
    shell.sim = sim
    return shell, image_cam, live, sim


def test_sim_view_is_a_sixth_view_only_with_a_sim():
    shell, _, _ = demo("ok")
    assert "SIM" not in shell.views and shell.handle_key(ord("6")) is False
    shell, _, _, _ = shell_with_sim()
    assert shell.views[-1] == "SIM" and shell.handle_key(ord("6")) and shell.view == "SIM"


def test_top_bar_says_sim_mujoco():
    import cv2

    shell, cam, live, _ = shell_with_sim()
    shell.render(cam, live)
    assert any(label == "SIM MUJOCO" for label in shell.last_texts)
    assert cv2 is not None


def test_sim_view_renders_scene_and_status():
    shell, cam, live, _ = shell_with_sim()
    shell.view = "SIM"
    canvas = shell.render(cam, live)
    assert np.all(canvas == np.array((10, 200, 30), np.uint8), axis=2).sum() > 100_000
    texts = " ".join(shell.last_texts)
    assert "3.5 N" in texts and "ON" in texts and "12.3 s" in texts


def test_render_unavailable_is_shown_not_raised():
    shell, cam, live, _ = shell_with_sim(image=None, error="no OpenGL context")
    shell.view = "SIM"
    shell.render(cam, live)
    assert any("render unavailable" in t for t in shell.last_texts)


def test_r_is_ignored_while_servoing(capsys):
    shell, _, _, sim = shell_with_sim("ok")
    shell.view = "SIM"
    assert shell.handle_key(ord("r")) is True
    assert sim.resets == 0
    assert "[sim] R ignored while servoing" in capsys.readouterr().out


def test_r_resets_while_halted():
    shell, _, _, sim = shell_with_sim("halted")
    shell.view = "SIM"
    shell.handle_key(ord("r"))
    assert sim.resets == 1


def test_x_triggers_emergency_stop():
    shell, _, _, sim = shell_with_sim("ok")
    shell.view = "SIM"
    shell.handle_key(ord("x"))
    assert sim.stops == 1


def test_r_and_x_do_nothing_outside_the_sim_view():
    shell, _, _, sim = shell_with_sim("halted")
    shell.view = "OPERATE"
    assert shell.handle_key(ord("r")) is False and shell.handle_key(ord("x")) is False
    assert sim.resets == 0 and sim.stops == 0


def test_red_means_alarm_and_nothing_else_in_the_sim_view():
    shell, cam, live, _ = shell_with_sim("ok")
    shell.view = "SIM"
    canvas = shell.render(cam, live)
    assert int(np.all(canvas == np.array(T.ALARM, np.uint8), axis=2).sum()) == 0


def test_sim_keys_never_reach_the_robot(monkeypatch):
    from test_operator_shell import _run_v2

    import sim_bridge

    holder = {}
    real = sim_bridge.make_shell

    def make(args, source, robot, tel):
        shell, console = real(args, source, robot, tel)
        shell.sim = FakeSim(FakeRenderer(SCENE))
        holder["sim"] = shell.sim
        return shell, console

    monkeypatch.setattr(sim_bridge, "make_shell", make)
    _, (link,) = _run_v2(monkeypatch, [ord("6"), ord("x"), ord("r"), ord("q")], [])
    assert link.calls == ["connect", None, None, None, "shutdown"]
    assert holder["sim"].stops == 1


mujoco = pytest.importorskip("mujoco")


def test_scene_renderer_produces_frames_in_its_own_thread():
    from simulation.render import SceneRenderer, SimHandle
    from simulation.sim_arm import SimArm

    arm = SimArm()
    renderer = SceneRenderer(arm, width=320, height=240, hz=15)
    try:
        deadline = time.monotonic() + 10
        while renderer.frame() is None and renderer.error is None and time.monotonic() < deadline:
            time.sleep(0.05)
        if renderer.error is not None:
            pytest.skip(f"no OpenGL here: {renderer.error}")
        img = renderer.frame()
        assert img.shape == (240, 320, 3) and img.dtype == np.uint8
        t0 = time.perf_counter()
        for _ in range(100):
            renderer.frame()
        assert (time.perf_counter() - t0) / 100 < 0.001, "frame() never blocks on rendering"
        handle = SimHandle(arm, renderer)
        st = handle.status()
        assert set(st) >= {"contact_n", "tool_on", "part_in_bin", "sim_time_s"}
    finally:
        renderer.close()
    assert not renderer.thread.is_alive()

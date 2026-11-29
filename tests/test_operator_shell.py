"""Operator shell (--ui v2): every view renders, keys and clicks only change the view, the shell
never touches the robot, colour is reserved for abnormal states, and v1 stays the default."""
import io
import statistics
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

import sim_bridge
from fakes import FakeArm
from test_safety import _Capture, _Holistic, _Link
from ui import shell as sh
from ui import theme as T
from ui.console import ConsoleTee
from ui.demo import demo

STATES = ("ok", "lost", "halted")


def colour_pixels(canvas, bgr):
    return int(np.all(canvas == np.array(bgr, np.uint8), axis=2).sum())


@pytest.mark.parametrize("view", sh.VIEWS)
@pytest.mark.parametrize("state", STATES)
def test_every_view_renders_in_every_state(view, state):
    shell, image, live = demo(state, view)
    canvas = shell.render(image, live)
    assert canvas.shape == (sh.H, sh.W, 3) and canvas.dtype == np.uint8


@pytest.mark.parametrize("view", sh.VIEWS)
def test_views_render_without_any_data(view):
    from telemetry.bus import TelemetryBus

    shell = sh.OperatorShell(TelemetryBus(record=False), dry_run=True)
    shell.view = view
    live = sh.live_values(None, False, (None, None, None), None, None, None, None, None, False, None, None)
    assert shell.render(np.zeros((480, 640, 3), np.uint8), live).shape == (sh.H, sh.W, 3)


def test_red_means_alarm_and_nothing_else():
    """ISA-101: in normal operation nothing on screen is drawn in the alarm colour."""
    for view in sh.VIEWS:
        shell, image, live = demo("ok", view)
        assert colour_pixels(shell.render(image, live), T.ALARM) == 0, view
    shell, image, live = demo("halted", "OPERATE")
    canvas = shell.render(image, live)
    assert colour_pixels(canvas, T.ALARM) > 5000  # state pill, SYSTEM title, banner over the video
    assert np.all(canvas[sh.CONTENT_Y + 30, 40] == np.array(T.ALARM, np.uint8)), "HALTED banner"


def test_render_is_cheap():
    """The median is the render's own cost (p50 2-6 ms on the lab laptop); the p95 bound only
    catches a real blow-up, since a busy host's scheduler pauses land in the tail."""
    medians, tails = {}, {}
    for view in sh.VIEWS:
        shell, image, live = demo("ok", view)
        shell.render(image, live)
        samples = []
        for _ in range(60):
            t0 = time.perf_counter()
            shell.render(image, live)
            samples.append((time.perf_counter() - t0) * 1000)
        medians[view] = statistics.median(samples)
        tails[view] = statistics.quantiles(samples, n=20)[18]
    assert max(medians.values()) < 10.0, medians
    assert max(tails.values()) < 40.0, tails


def test_view_keys_and_toggles():
    shell, _, _ = demo("ok")
    for key, view in ((ord("2"), "TELEMETRY"), (ord("5"), "CONNECTIONS"), (9, "OPERATE"), (ord("4"), "LOG")):
        assert shell.handle_key(key) and shell.view == view
    for key, attr in ((ord("s"), "overlay"), (ord("W"), "trail"), (ord("h"), "help")):
        before = getattr(shell, attr)
        assert shell.handle_key(key) and getattr(shell, attr) is not before
    assert shell.handle_key(ord("f")) and shell.fullscreen  # no window: only the flag changes


@pytest.mark.parametrize("key", [ord("e"), ord("E"), ord("y"), ord("Y"), ord("q"), 27, 255, -1, None, ord("x")])
def test_safety_and_quit_keys_are_never_taken(key):
    shell, _, _ = demo("halted")
    view = shell.view
    assert shell.handle_key(key) is False and shell.view == view


def test_clicks_switch_views_and_toggles():
    import cv2

    shell, image, live = demo("ok")
    shell.render(image, live)
    tab = next(h for h in shell.hits if h[1] == 0 and h[0] > 600)  # a tab right of OPERATE
    shell.on_mouse(cv2.EVENT_LBUTTONDOWN, tab[0] + 5, 20)
    assert shell.view != "OPERATE"
    shell.render(image, live)
    chip = next(h for h in shell.hits if h[1] > sh.H - sh.DOCK)  # first dock chip: S overlay
    shell.on_mouse(cv2.EVENT_RBUTTONDOWN, chip[0] + 3, chip[1] + 3)
    assert shell.overlay is True, "only a left click acts"
    shell.on_mouse(cv2.EVENT_LBUTTONDOWN, chip[0] + 3, chip[1] + 3)
    assert shell.overlay is False


class ReadOnlyRobot:
    """Has the attributes the shell may read; any other access fails the test."""

    def __init__(self):
        self.status, self.halted, self.halt_id, self.ip = "SERVO", False, 0, "127.0.0.1"
        self.arm = FakeArm()

    def __getattr__(self, name):
        raise AssertionError(f"the shell touched robot.{name}")


def test_the_shell_never_touches_the_robot():
    shell, image, live = demo("ok")
    shell.robot = ReadOnlyRobot()
    for view in sh.VIEWS:
        shell.view = view
        shell.render(image, live)
        for key in (ord("s"), ord("w"), ord("h"), 9):
            shell.handle_key(key)
    assert shell.robot.arm.calls == []


def test_console_tee_keeps_lines_and_passes_them_through():
    out = io.StringIO()
    tee = ConsoleTee(out)
    tee.write("[safety] HALTED 1/31")
    tee.write(" - press E then Y\nsecond\n\n")
    assert out.getvalue() == "[safety] HALTED 1/31 - press E then Y\nsecond\n\n"
    assert [line for _, line in tee.recent()] == ["[safety] HALTED 1/31 - press E then Y", "second"]


def test_log_shows_events_and_console_in_time_order():
    shell, image, live = demo("halted", "LOG")
    lines = shell._log_lines(50)
    assert [t for t, *_ in lines] == sorted(t for t, *_ in lines)
    assert any(src == "console" and "HALTED" in text for _, src, text, _ in lines)
    assert any(src == "event" and text.startswith("halted") for _, src, text, _ in lines)


# ---- run() integration -----------------------------------------------------------------------

def _run_v2(monkeypatch, keys, argv):
    _Link.instances.clear()
    seq = iter(keys)
    shown = []
    monkeypatch.setattr(sim_bridge, "RobotLink", _Link)
    monkeypatch.setattr(sim_bridge.cv2, "VideoCapture", _Capture)
    monkeypatch.setattr(sim_bridge.cv2, "imshow", lambda name, img: shown.append(img.shape))
    monkeypatch.setattr(sim_bridge.cv2, "pollKey", lambda: next(seq), raising=False)
    monkeypatch.setattr(sim_bridge.cv2, "waitKey", lambda *_a: pytest.fail("v2 must not wait"))
    monkeypatch.setattr(sim_bridge.cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(sim_bridge.cv2, "namedWindow", lambda *a, **k: None)
    monkeypatch.setattr(sim_bridge.cv2, "resizeWindow", lambda *a, **k: None)
    monkeypatch.setattr(sim_bridge.cv2, "setMouseCallback", lambda *a, **k: None)
    monkeypatch.setattr(sim_bridge.mp_holistic, "Holistic", _Holistic)
    monkeypatch.setattr(sys, "argv", ["sim_bridge.py", "--ui", "v2", *argv])
    stdout = sys.stdout
    sim_bridge.run(sim_bridge.parse_args())
    assert sys.stdout is stdout, "the console tee is removed on exit"
    return shown, _Link.instances


def test_v2_shows_the_shell_and_view_keys_never_reach_the_robot(monkeypatch):
    shown, (link,) = _run_v2(monkeypatch, [ord("3"), ord("e"), 9, ord("y"), ord("q")], [])
    assert set(shown) == {(sh.H, sh.W, 3)}
    # view keys are reported as "no key"; E and Y still reach the safety logic
    assert link.calls == ["connect", None, ord("e"), None, ord("y"), "shutdown"]


def test_v2_works_in_dry_run(monkeypatch):
    shown, links = _run_v2(monkeypatch, [ord("2"), ord("4"), ord("q")], ["--dry-run"])
    assert links == [] and len(shown) == 3


def test_v1_is_still_the_default():
    assert sim_bridge.parse_args([]).ui == "v1"


def test_v2_without_record_writes_nothing(monkeypatch, tmp_path):
    _run_v2(monkeypatch, [ord("q")], ["--dry-run", "--sessions-dir", str(tmp_path)])
    assert list(tmp_path.iterdir()) == []


def test_live_values_carry_this_frames_state():
    live = sh.live_values(21.0, True, (0.9, 0.8, 0.7), np.array([1.0, 2.0, 3.0]), None, 0.3, "index",
                          "Z", True, np.array([1.0, 2.0, 3.0]), False)
    assert live["commanded"] == [1.0, 2.0, 3.0] and live["lock_axis"] == "Z" and live["gripper_closed"]
    assert SimpleNamespace(**live).orientation == [1.0, 2.0, 3.0]

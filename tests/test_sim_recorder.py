"""Episode recording: the npz format, replaying recorded actions, and human episodes."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from simulation.env import Lite6PickEnv  # noqa: E402
from simulation.recorder import EpisodeRecorder, delta_actions, load_episode  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_round_trip(tmp_path):
    rec = EpisodeRecorder(tmp_path, {"seed": 5, "tool": "suction", "source": "oracle",
                                     "orientation_varies": False, "start_command": [250.0, 0.0, 200.0, 180.0, 0.0, 0.0]})
    rng = np.random.default_rng(0)
    rows = []
    for k in range(50):
        row = dict(t_s=k / 30, joints_deg=rng.normal(size=6), tcp=rng.normal(size=6),
                   command_pose=rng.normal(size=6), tool_cmd=float(k % 2), part_pos_mm=rng.normal(size=3),
                   part_quat=rng.normal(size=4), image=rng.integers(0, 255, (24, 32, 3), dtype=np.uint8))
        rows.append(row)
        rec.add(**row)
    path = rec.close(success=True)
    assert path.parent == tmp_path and path.name.startswith("episode_") and path.suffix == ".npz"
    ep = load_episode(path)
    np.testing.assert_allclose(ep["joints"], [r["joints_deg"] for r in rows])
    np.testing.assert_array_equal(ep["images"], np.stack([r["image"] for r in rows]))
    assert ep["meta"]["success"] is True and ep["meta"]["seed"] == 5 and ep["meta"]["source"] == "oracle"
    assert ep["images"].dtype == np.uint8 and ep["t"].shape == (50,)


def test_recording_without_images_has_no_image_array(tmp_path):
    rec = EpisodeRecorder(tmp_path, {"seed": 0, "source": "oracle", "start_command": [0.0] * 6})
    rec.add(0.0, np.zeros(6), np.zeros(6), np.zeros(6), 0.0, np.zeros(3), np.zeros(4))
    ep = load_episode(rec.close(False))
    assert "images" not in ep and ep["meta"]["success"] is False


def test_delta_actions_match_env_action_space(tmp_path):
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "sim_oracle_demos.py"), "--tool", "suction",
                          "--seeds", "1", "--first-seed", "7", "--record", str(tmp_path)],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    (path,) = tmp_path.glob("episode_*.npz")
    ep = load_episode(path)
    assert ep["meta"]["success"] is True and ep["images"].shape[1:] == (96, 96, 3)
    actions = delta_actions(ep)
    assert actions.shape == (len(ep["t"]), 4) and np.all(np.abs(actions[:, :3]) <= 8.0 + 1e-9)
    env = Lite6PickEnv(image_size=None)
    env.reset(seed=ep["meta"]["seed"])
    success = False
    for a in actions:
        _, _, terminated, _, info = env.step(a)
        if terminated:
            success = info["success"]
            break
    assert success, "replaying the recorded actions reproduces the success"


def test_human_episode_boundaries(monkeypatch, tmp_path):
    import fakes
    import sim_bridge
    from test_operator_shell import _run_v2  # noqa: F401  (same harness conventions)

    frames = 90
    keys = iter([-1] * 30 + [ord("6"), ord("x")] + [-1] * 20 + [ord("r")] + [-1] * 36 + [ord("q")])
    monkeypatch.setattr(sim_bridge.cv2, "VideoCapture", lambda *a, **k: fakes.FakeCapture(frames=frames))
    monkeypatch.setattr(sim_bridge.cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(sim_bridge.cv2, "pollKey", lambda: next(keys), raising=False)
    for name in ("destroyAllWindows", "namedWindow", "resizeWindow", "setMouseCallback"):
        monkeypatch.setattr(sim_bridge.cv2, name, lambda *a, **k: None)
    monkeypatch.setattr(sim_bridge.mp_holistic, "Holistic", fakes.FakeHolistic)
    stdout = sys.stdout
    try:
        sim_bridge.run(sim_bridge.parse_args(["--sim", "mujoco", "--ui", "v2", "--record",
                                              "--sessions-dir", str(tmp_path)]))
    finally:
        sys.stdout = stdout
    files = sorted((tmp_path / "sim").glob("episode_*.npz"))
    assert len(files) == 2, files  # one closed by R, one by quit
    for f in files:
        ep = load_episode(f)
        assert ep["meta"]["source"] == "human" and ep["meta"]["orientation_varies"] is False
        assert len(ep["t"]) > 5
        with np.load(f) as raw:
            assert set(raw.files) <= {"t", "joints", "tcp", "command", "tool", "part_pos", "part_quat",
                                      "images", "meta"}, "no operator camera frames"
        assert "images" not in ep or ep["images"].shape[1:] == (96, 96, 3), "same size the agent sees"
    assert json.loads(json.dumps(load_episode(files[0])["meta"]))["success"] is False

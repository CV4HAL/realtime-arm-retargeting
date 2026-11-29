"""Lite6PickEnv: the headless agent environment on SimArm."""
import time

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from simulation.env import Lite6PickEnv  # noqa: E402
from simulation.model import BOX_CENTER_MM, BOX_HALF_MM  # noqa: E402


def rollout(env, actions):
    obs = [env.reset(seed=3)]
    for a in actions:
        obs.append(env.step(a)[0])
    return obs


def test_same_seed_same_actions_same_observations():
    rng = np.random.default_rng(0)
    actions = np.column_stack([rng.uniform(-8, 8, (100, 3)), rng.integers(0, 2, 100)])
    a, b = rollout(Lite6PickEnv(image_size=None), actions), rollout(Lite6PickEnv(image_size=None), actions)
    for oa, ob in zip(a, b):
        for key in oa:
            np.testing.assert_array_equal(oa[key], ob[key])


def test_different_seeds_move_the_part():
    env = Lite6PickEnv(image_size=None)
    spots = [env.reset(seed=s)["part_pos_mm"][:2] for s in range(8)]
    assert len({tuple(np.round(p, 3)) for p in spots}) == 8
    centre = np.array([250.0, -60.0])
    assert all(np.all(np.abs(p - centre) <= 30.0 + 1.0) for p in spots)


def test_reset_starts_at_the_box_centre_pointing_down():
    obs = Lite6PickEnv(image_size=None).reset(seed=0)
    assert np.linalg.norm(obs["tcp"][:3] - BOX_CENTER_MM) < 0.5
    assert abs(abs(obs["tcp"][3]) - 180.0) < 0.5 and abs(obs["tcp"][4]) < 0.5


def test_actions_are_clipped_and_boxed():
    env = Lite6PickEnv(image_size=None)
    env.reset(seed=0)
    env.step([100.0, 0.0, 0.0, 0.0])
    assert env.target_mm[0] == pytest.approx(BOX_CENTER_MM[0] + 8.0)
    for _ in range(40):
        env.step([0.0, 0.0, 8.0, 0.0])
    assert env.target_mm[2] == pytest.approx(BOX_CENTER_MM[2] + BOX_HALF_MM[2])


def test_collision_terminates_with_failure():
    """At the lowest TCP height the cup cannot clear the bin wall: driving into it is a C31."""
    env = Lite6PickEnv(image_size=None)
    env.reset(seed=0)
    for _ in range(20):
        env.step([0.0, 0.0, -8.0, 0.0])
    result = None
    for _ in range(200):
        obs, reward, terminated, truncated, info = env.step([0.0, 8.0, 0.0, 0.0])
        if terminated:
            result = (reward, info)
            break
    assert result is not None, "never hit the wall"
    reward, info = result
    assert reward == 0.0 and info["fault"] == 31 and info["success"] is False


def test_success_needs_the_part_in_the_bin_and_the_tool_off():
    env = Lite6PickEnv(image_size=None)
    env.reset(seed=0)
    env.arm.place_part(env.arm.bin_centre_mm() + [0.0, 0.0, 25.0])
    _, reward, terminated, _, info = env.step([0.0, 0.0, 0.0, 1.0])  # tool on: not yet
    assert reward == 0.0 and not info["success"]
    for _ in range(30):
        _, reward, terminated, _, info = env.step([0.0, 0.0, 0.0, 0.0])
        if terminated:
            break
    assert reward == 1.0 and terminated and info["success"] is True


def test_truncates_at_max_seconds():
    env = Lite6PickEnv(image_size=None, max_seconds=1.0)
    env.reset(seed=0)
    for k in range(100):
        _, _, terminated, truncated, _ = env.step([0.0, 0.0, 0.0, 0.0])
        if truncated:
            break
    assert truncated and not terminated and 25 <= k + 1 <= 35


def test_headless_runs_5x_faster_than_real_time():
    env = Lite6PickEnv(image_size=None)
    env.reset(seed=0)
    t0 = time.perf_counter()
    for k in range(300):
        env.step([np.sin(k / 10) * 4, np.cos(k / 10) * 4, 0.0, 0.0])
    wall = time.perf_counter() - t0
    assert env.arm.sim_time_s >= 9.0 and wall < env.arm.sim_time_s / 5, (wall, env.arm.sim_time_s)


def test_image_observation_from_the_scene_camera():
    try:
        env = Lite6PickEnv(image_size=(96, 128))
    except Exception as exc:  # no OpenGL on this machine
        pytest.skip(f"no OpenGL: {exc}")
    try:
        obs = env.reset(seed=1)
        assert obs["image"].shape == (96, 128, 3) and obs["image"].dtype == np.uint8
        assert obs["image"].std() > 5, "a real picture, not a blank frame"
    finally:
        env.close()

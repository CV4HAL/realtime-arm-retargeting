"""The scripted oracle solves the pick-place task, so the environment loop is proven to work."""
import subprocess
import sys
from pathlib import Path

import pytest

mujoco = pytest.importorskip("mujoco")

from simulation.env import Lite6PickEnv  # noqa: E402
from simulation.oracle import OraclePolicy, run_episode  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("tool", ["suction", "gripper"])
def test_oracle_solves_9_of_10_seeds(tool):
    env = Lite6PickEnv(tool=tool, image_size=None)
    results = [run_episode(env, OraclePolicy(env), seed=s)["success"] for s in range(10)]
    assert sum(results) >= 9, results


def test_oracle_phases_run_in_order():
    env = Lite6PickEnv(image_size=None)
    policy = OraclePolicy(env)
    seen = []
    obs = env.reset(seed=0)
    for _ in range(2000):
        action = policy.act(obs)
        if not seen or seen[-1] != policy.phase:
            seen.append(policy.phase)
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break
    assert seen == ["above_part", "descend", "grip", "lift", "above_bin", "descend_bin", "release"]


def test_the_script_reports_success_and_its_exit_code():
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "sim_oracle_demos.py"),
                          "--tool", "suction", "--seeds", "3"], capture_output=True, text=True)
    assert "success 3/3" in out.stdout and out.returncode == 0, out.stdout + out.stderr

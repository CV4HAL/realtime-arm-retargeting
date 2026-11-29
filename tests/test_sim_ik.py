"""Damped least-squares IK on the Lite 6 TCP."""
import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from simulation.ik import solve_ik, tcp_pose  # noqa: E402
from simulation.model import BOX_CENTER_MM, BOX_HALF_MM, build_model  # noqa: E402

DOWN = (180.0, 0.0, 0.0)


@pytest.fixture(scope="module")
def sm():
    return build_model(tool="suction", scene=False)


def home(sm):
    return np.radians(sm.home_qpos_deg)


def test_reaches_random_targets_in_the_box(sm):
    data = mujoco.MjData(sm.model)
    rng = np.random.default_rng(7)
    for _ in range(50):
        target = BOX_CENTER_MM + rng.uniform(-1, 1, 3) * BOX_HALF_MM
        r = solve_ik(sm, data, target, DOWN, home(sm))
        assert r.converged and r.pos_err_mm < 0.5 and r.rot_err_deg < 0.1, (target, r)
        pos, _ = tcp_pose(sm, r.q_rad)
        assert np.linalg.norm(pos - target) < 0.5


def test_unreachable_target_returns_the_closest_pose(sm):
    data = mujoco.MjData(sm.model)
    target = np.array([900.0, 0.0, 200.0])
    r = solve_ik(sm, data, target, DOWN, home(sm))
    assert r.converged is False
    assert np.all(np.isfinite(r.q_rad))
    lo = sm.model.jnt_range[list(sm.arm_joint_ids), 0]
    hi = sm.model.jnt_range[list(sm.arm_joint_ids), 1]
    assert np.all(r.q_rad >= lo - 1e-9) and np.all(r.q_rad <= hi + 1e-9)
    reached, _ = tcp_pose(sm, r.q_rad)
    start, _ = tcp_pose(sm, home(sm))
    assert np.linalg.norm(reached - target) < np.linalg.norm(start - target)


def test_ik_does_not_touch_the_callers_data(sm):
    data = mujoco.MjData(sm.model)
    data.qpos[sm.arm_qpos_adr] = home(sm)
    before = data.qpos.copy()
    solve_ik(sm, data, BOX_CENTER_MM + [30.0, 20.0, -10.0], DOWN, home(sm))
    np.testing.assert_array_equal(data.qpos, before)

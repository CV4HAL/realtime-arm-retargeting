"""MuJoCo Lite 6 model: calibration against the controller, tools and the pick-place scene."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from simulation.model import BOX_CENTER_MM, BOX_HALF_MM, build_model  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "lite6_fk_ufactory.json"


def rpy_matrix(roll, pitch, yaw):
    """SDK roll-pitch-yaw (Z-Y-X), radians."""
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch),
                              math.cos(yaw), math.sin(yaw))
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def fk_errors(sm):
    data = mujoco.MjData(sm.model)
    worst_mm = worst_deg = 0.0
    for pose in json.loads(FIXTURE.read_text(encoding="utf-8"))["poses"]:
        data.qpos[sm.arm_qpos_adr] = np.radians(pose["joints_deg"])
        mujoco.mj_forward(sm.model, data)
        expected = np.asarray(pose["flange_mm_deg"], float)
        worst_mm = max(worst_mm, float(np.linalg.norm(data.site_xpos[sm.flange_site] * 1000 - expected[:3])))
        R = data.site_xmat[sm.flange_site].reshape(3, 3)
        cos = (np.trace(R.T @ rpy_matrix(*np.radians(expected[3:]))) - 1) / 2
        worst_deg = max(worst_deg, math.degrees(math.acos(min(1.0, max(-1.0, cos)))))
    return worst_mm, worst_deg


def at_home(sm):
    data = mujoco.MjData(sm.model)
    data.qpos[sm.arm_qpos_adr] = np.radians(sm.home_qpos_deg)
    mujoco.mj_forward(sm.model, data)
    return data


def test_calibrated_fk_matches_the_controller():
    mm, deg = fk_errors(build_model(tool="none", scene=False))
    assert mm < 0.1 and deg < 0.01, (mm, deg)


def test_uncalibrated_model_is_off_by_about_a_millimetre():
    mm, _ = fk_errors(build_model(tool="none", scene=False, calibrate=False))
    assert 0.5 < mm < 2.0, mm


@pytest.mark.parametrize("tool, offset", [("suction", 61.1), ("gripper", 81.1), ("none", 0.0)])
def test_tcp_offsets(tool, offset):
    sm = build_model(tool=tool, scene=False)
    assert sm.tcp_offset_mm == pytest.approx(offset)
    data = at_home(sm)
    flange_z = data.site_xmat[sm.flange_site].reshape(3, 3)[:, 2]
    delta = (data.site_xpos[sm.tcp_site] - data.site_xpos[sm.flange_site]) * 1000
    assert np.allclose(delta, flange_z * offset, atol=1e-6)


def test_gripper_closes_with_positive_force():
    sm = build_model(tool="gripper", scene=False)
    data = at_home(sm)
    data.ctrl[:6] = np.radians(sm.home_qpos_deg)
    finger = sm.model.jnt_qposadr[mujoco.mj_name2id(sm.model, mujoco.mjtObj.mjOBJ_JOINT, "gripper_left_finger")]
    for force, check in ((+10.0, lambda q: q > -0.5), (-10.0, lambda q: q < -7.0)):
        data.ctrl[sm.tool_actuator] = force
        for _ in range(int(0.5 / sm.model.opt.timestep)):
            mujoco.mj_step(sm.model, data)
        assert check(data.qpos[finger] * 1000), (force, data.qpos[finger] * 1000)


def inside_box(p_mm):
    return bool(np.all(np.abs(np.asarray(p_mm) - BOX_CENTER_MM) <= BOX_HALF_MM))


@pytest.mark.parametrize("tool", ["suction", "gripper"])
def test_scene_part_is_reachable_inside_the_box(tool):
    sm = build_model(tool=tool)
    data = at_home(sm)
    data.ctrl[:6] = np.radians(sm.home_qpos_deg)
    for _ in range(int(1.0 / sm.model.opt.timestep)):
        mujoco.mj_step(sm.model, data)
    part = data.xpos[sm.part_body] * 1000
    assert part[2] > 90.0, "the part rests on the platform"
    top_face = part + [0, 0, 15.0]
    assert inside_box(top_face), top_face            # suction: TCP on the top face
    assert inside_box(part), part                    # gripper: TCP at the part centre
    bin_centre = data.xpos[sm.bin_body] * 1000
    assert inside_box(bin_centre + [0, 0, 60.0]), bin_centre  # release above the rim


def test_availability_flag():
    import simulation

    assert simulation.is_available() is True
    assert (simulation.SIM_ASSETS / "lite6.xml").exists()


@pytest.mark.parametrize("tool", ["suction", "gripper"])
def test_scene_keeps_the_arm_names_and_indices(tool):
    """Attaching the arm into the scene must not rename it (the default prefix would)."""
    sm = build_model(tool=tool)
    names = {sm.model.joint(j).name for j in sm.arm_joint_ids}
    assert names == {f"joint{i}" for i in range(1, 7)}
    data = at_home(sm)
    data.ctrl[:6] = np.radians(sm.home_qpos_deg)
    for _ in range(int(0.5 / sm.model.opt.timestep)):
        mujoco.mj_step(sm.model, data)
    np.testing.assert_allclose(np.degrees(data.qpos[sm.arm_qpos_adr]), sm.home_qpos_deg, atol=0.05)

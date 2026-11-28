"""Damped least-squares inverse kinematics on the TCP site, plus SDK roll-pitch-yaw helpers.

Angles follow the xArm SDK: roll-pitch-yaw applied Z-Y-X (R = Rz(yaw) Ry(pitch) Rx(roll)).
"""
from dataclasses import dataclass

import mujoco
import numpy as np

_SCRATCH = {}
MAX_STEP_RAD = 0.25


@dataclass(frozen=True)
class IKResult:
    q_rad: np.ndarray
    pos_err_mm: float
    rot_err_deg: float
    converged: bool


def rpy_to_matrix(rpy_deg):
    r, p, y = np.radians(np.asarray(rpy_deg, float))
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def matrix_to_rpy(R):
    pitch = np.arcsin(-np.clip(R[2, 0], -1.0, 1.0))
    if abs(np.cos(pitch)) > 1e-9:
        roll = np.arctan2(R[2, 1], R[2, 2])
        yaw = np.arctan2(R[1, 0], R[0, 0])
    else:  # gimbal lock: put everything in yaw
        roll, yaw = 0.0, np.arctan2(-R[0, 1], R[1, 1])
    return np.degrees([roll, pitch, yaw])


def _rotation_error(R_target, R):
    """Axis-angle vector (rad) that rotates R onto R_target, in the world frame."""
    E = R_target @ R.T
    cos = np.clip((np.trace(E) - 1) / 2, -1.0, 1.0)
    angle = np.arccos(cos)
    if angle < 1e-9:
        return np.zeros(3)
    axis = np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])
    s = np.linalg.norm(axis)
    if s < 1e-12:  # 180 degrees: pick the axis from the symmetric part
        w, v = np.linalg.eigh((E + np.eye(3)) / 2)
        axis = v[:, np.argmax(w)]
        s = 1.0
    return axis / s * angle


def _scratch(sm):
    d = _SCRATCH.get(id(sm.model))
    if d is None or d[0] is not sm.model:
        d = (sm.model, mujoco.MjData(sm.model))
        _SCRATCH[id(sm.model)] = d
    return d[1]


def tcp_pose(sm, q_rad):
    """TCP position (mm) and rotation matrix for arm joints q (rad), on a scratch MjData."""
    d = _scratch(sm)
    d.qpos[sm.arm_qpos_adr] = q_rad
    mujoco.mj_kinematics(sm.model, d)
    mujoco.mj_comPos(sm.model, d)
    return d.site_xpos[sm.tcp_site] * 1000.0, d.site_xmat[sm.tcp_site].reshape(3, 3).copy()


def solve_ik(sm, data, target_pos_mm, target_rpy_deg, q0_rad, max_iter=50, tol_mm=0.05,
             damping=1e-3, tol_deg=0.05):
    """Joint angles that put the TCP at the target pose, starting from q0. `data` is only read
    (its non-arm state, e.g. a held object, is irrelevant to the arm's kinematics)."""
    model = sm.model
    d = _scratch(sm)
    d.qpos[:] = data.qpos
    lo = model.jnt_range[list(sm.arm_joint_ids), 0]
    hi = model.jnt_range[list(sm.arm_joint_ids), 1]
    q = np.clip(np.asarray(q0_rad, float).copy(), lo, hi)
    p_t = np.asarray(target_pos_mm, float) / 1000.0
    R_t = rpy_to_matrix(target_rpy_deg)
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    best = None
    for _ in range(max_iter + 1):
        d.qpos[sm.arm_qpos_adr] = q
        mujoco.mj_kinematics(model, d)
        mujoco.mj_comPos(model, d)
        p = d.site_xpos[sm.tcp_site]
        R = d.site_xmat[sm.tcp_site].reshape(3, 3)
        e = np.concatenate([p_t - p, _rotation_error(R_t, R)])
        pos_err, rot_err = np.linalg.norm(e[:3]) * 1000, np.degrees(np.linalg.norm(e[3:]))
        if best is None or pos_err + rot_err < best[1] + best[2]:
            best = (q.copy(), pos_err, rot_err)
        if pos_err < tol_mm and rot_err < tol_deg:
            return IKResult(q.copy(), float(pos_err), float(rot_err), True)
        mujoco.mj_jacSite(model, d, jacp, jacr, sm.tcp_site)
        J = np.vstack([jacp[:, sm.arm_dof_adr], jacr[:, sm.arm_dof_adr]])
        dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), e)
        n = np.linalg.norm(dq)
        if n > MAX_STEP_RAD:
            dq *= MAX_STEP_RAD / n
        q = np.clip(q + dq, lo, hi)
    q_best, pos_err, rot_err = best
    return IKResult(q_best, float(pos_err), float(rot_err), bool(pos_err < tol_mm and rot_err < tol_deg))

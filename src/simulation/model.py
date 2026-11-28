"""Build the MuJoCo model: the vendored Menagerie Lite 6, calibrated to the controller's link
lengths, with a tool (suction cup or gripper) and, optionally, the pick-place scene.

Calibration: the published URDF's link offsets are a few tenths of a millimetre longer than the
controller's nominal ones. Setting them to the nominal values makes MuJoCo's forward kinematics
match the UFACTORY controller to 0.003 mm (tests/fixtures/lite6_fk_ufactory.json).
"""
from dataclasses import dataclass

import mujoco
import numpy as np

from simulation import SIM_ASSETS, SIM_SCENES

BOX_CENTER_MM = np.array([250.0, 0.0, 200.0])   # same as sim_bridge.BOX_CENTER_MM
BOX_HALF_MM = np.array([100.0, 150.0, 100.0])   # same as sim_bridge.BOX_HALF_SIZE_MM
HOME_QPOS_DEG = (0.0, 0.0, 90.0, 0.0, 90.0, 0.0)

# metres, from the controller's nominal kinematics
CALIBRATED_OFFSETS = {
    "link1": (0.0, 0.0, 0.2433),
    "link3": (0.2000, 0.0, 0.0),
    "link4": (0.087, -0.2276, 0.0),
    "link6": (0.0, 0.0615, 0.0),
}
SUCTION_TCP_M = 0.0611      # tip of the vendored vacuum_gripper_lite mesh
GRIPPER_TCP_M = 0.0811      # Menagerie end_effector site
SUCTION_GAIN_N = 5.0        # adhesion force at full suction: ~10x a 50 g part's weight
TOOLS = ("suction", "gripper", "none")


@dataclass(frozen=True)
class SimModel:
    model: object
    tool: str
    arm_joint_ids: tuple
    arm_qpos_adr: tuple
    arm_dof_adr: tuple
    flange_site: int
    tcp_site: int
    tcp_offset_mm: float
    tool_actuator: int
    part_body: int
    part_joint: int
    bin_body: int
    scene_camera: int
    robot_geom_ids: frozenset
    home_qpos_deg: tuple = HOME_QPOS_DEG


def _arm_spec(tool, calibrate):
    source = "lite6_gripper_wide.xml" if tool == "gripper" else "lite6.xml"
    spec = mujoco.MjSpec.from_file(str(SIM_ASSETS / source))
    if calibrate:
        for name, pos in CALIBRATED_OFFSETS.items():
            spec.body(name).pos = list(pos)
    if tool == "suction":
        _add_suction(spec)
    elif tool == "none":
        spec.body("link6").add_site(name="tcp", pos=[0, 0, 0])
    return spec


def _add_suction(spec):
    spec.add_mesh(name="vacuum_gripper_lite", file="visual/vacuum_gripper_lite.stl")
    spec.add_mesh(name="vacuum_gripper_lite_c", file="collision/vacuum_gripper_lite.stl")
    cup = spec.body("link6").add_body(name="vacuum_cup", pos=[0, 0, 0], mass=0.15,
                                      inertia=[1e-4, 1e-4, 1e-4], explicitinertial=True)
    cup.add_geom(name="vacuum_gripper_lite", type=mujoco.mjtGeom.mjGEOM_MESH,
                 meshname="vacuum_gripper_lite", contype=0, conaffinity=0, group=2,
                 rgba=[0.92, 0.92, 0.92, 1])
    cup.add_geom(name="vacuum_gripper_lite_c", type=mujoco.mjtGeom.mjGEOM_MESH,
                 meshname="vacuum_gripper_lite_c", group=3, mass=0, density=0)
    tip = cup.add_body(name="suction_tip", pos=[0, 0, SUCTION_TCP_M - 0.002], mass=0.005,
                       inertia=[1e-7, 1e-7, 1e-7], explicitinertial=True)
    tip.add_geom(name="suction_tip", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.008, 0.002, 0],
                 rgba=[0.15, 0.15, 0.15, 1], friction=[1.2, 0.005, 0.0001])
    cup.add_site(name="tcp", pos=[0, 0, SUCTION_TCP_M])
    act = spec.add_actuator(name="suction", trntype=mujoco.mjtTrn.mjTRN_BODY, target="suction_tip")
    act.set_to_adhesion(gain=SUCTION_GAIN_N)
    act.ctrlrange = [0, 1]


def build_model(tool="suction", scene=True, calibrate=True):
    if tool not in TOOLS:
        raise ValueError(f"tool must be one of {TOOLS}, not {tool!r}")
    arm = _arm_spec(tool, calibrate)
    if scene:
        root = mujoco.MjSpec.from_file(str(SIM_SCENES / "pick_place.xml"))
        root.option.integrator = arm.option.integrator
        root.attach(arm, frame=root.worldbody.add_frame(name="arm_mount", pos=[0, 0, 0]))
        spec = root
    else:
        spec = arm
    model = spec.compile()
    return _describe(model, tool)


def _id(model, kind, name):
    return mujoco.mj_name2id(model, kind, name)


def _describe(model, tool):
    O = mujoco.mjtObj
    joints = tuple(_id(model, O.mjOBJ_JOINT, f"joint{i}") for i in range(1, 7))
    tcp_name = {"suction": "tcp", "gripper": "end_effector", "none": "tcp"}[tool]
    actuator = {"suction": "suction", "gripper": "gripper"}.get(tool)
    base = _id(model, O.mjOBJ_BODY, "link_base")
    robot_bodies = {b for b in range(model.nbody) if model.body_rootid[b] == base}
    robot_geoms = frozenset(g for g in range(model.ngeom)
                            if model.geom_bodyid[g] in robot_bodies and model.geom_contype[g] != 0)
    return SimModel(
        model=model, tool=tool, arm_joint_ids=joints,
        arm_qpos_adr=np.array([model.jnt_qposadr[j] for j in joints], dtype=int),
        arm_dof_adr=np.array([model.jnt_dofadr[j] for j in joints], dtype=int),
        flange_site=_id(model, O.mjOBJ_SITE, "attachment_site"),
        tcp_site=_id(model, O.mjOBJ_SITE, tcp_name),
        tcp_offset_mm={"suction": SUCTION_TCP_M, "gripper": GRIPPER_TCP_M, "none": 0.0}[tool] * 1000,
        tool_actuator=_id(model, O.mjOBJ_ACTUATOR, actuator) if actuator else -1,
        part_body=_id(model, O.mjOBJ_BODY, "part"),
        part_joint=_id(model, O.mjOBJ_JOINT, "part_free"),
        bin_body=_id(model, O.mjOBJ_BODY, "bin"),
        scene_camera=_id(model, O.mjOBJ_CAMERA, "scene"),
        robot_geom_ids=robot_geoms,
    )

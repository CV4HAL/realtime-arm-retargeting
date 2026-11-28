"""Record types, one per CSV file. Column order is the order of the dataclass fields.

Units: mm, degrees (the bridge runs with is_radian=False), A, deg C, V. Times are `*_ns` from
telemetry.clock.now_ns. Empty cells mean "not available", never zero.
"""
from dataclasses import dataclass, field, fields

XYZ = ("x", "y", "z")
RPY = ("roll", "pitch", "yaw")
JOINTS = tuple(range(1, 7))


def _expand(prefix, names):
    return [f"{prefix}_{n}" for n in names]


class _Record:
    STREAM = ""
    COLUMNS = ()

    def row(self):
        out = []
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, (list, tuple)):
                out.extend(_cell(v) for v in value)
            else:
                out.append(_cell(value))
        return out


def _cell(value):
    if value is None:
        return ""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return ""  # not available, never a number
        return f"{value:.6g}" if abs(value) >= 1e5 or (value != 0 and abs(value) < 1e-3) else f"{value:.4f}"
    return value


def _columns(spec):
    cols = []
    for name, names in spec:
        cols.extend([name] if names is None else _expand(name, names))
    return tuple(cols)


def _nones(n):
    return field(default_factory=lambda: [None] * n)


@dataclass(slots=True)
class FrameRecord(_Record):
    frame_idx: int = 0
    t_grab_start_ns: int = None
    t_grab_end_ns: int = None
    t_pose_end_ns: int = None
    t_map_end_ns: int = None
    t_goal_set_ns: int = None
    t_render_end_ns: int = None
    tracking: bool = False
    vis_shoulder: float = None
    vis_elbow: float = None
    vis_wrist: float = None
    sh_w: list = _nones(3)
    el_w: list = _nones(3)
    wr_w: list = _nones(3)
    wr_img: list = _nones(3)
    offset: list = _nones(3)
    target_raw: list = _nones(3)
    target_filt: list = _nones(3)
    commanded: list = _nones(3)
    gesture: str = None
    axis_lock: str = None
    gripper_cmd: bool = False
    lhand: list = _nones(3)
    orient_offset: list = _nones(3)
    clutch: bool = None

    STREAM = "frames"


FrameRecord.COLUMNS = _columns([
    ("frame_idx", None), ("t_grab_start_ns", None), ("t_grab_end_ns", None),
    ("t_pose_end_ns", None), ("t_map_end_ns", None), ("t_goal_set_ns", None),
    ("t_render_end_ns", None), ("tracking", None), ("vis_shoulder", None), ("vis_elbow", None),
    ("vis_wrist", None), ("sh_w", XYZ), ("el_w", XYZ), ("wr_w", XYZ), ("wr_img", XYZ),
    ("offset", XYZ), ("target_raw", XYZ), ("target_filt", XYZ), ("commanded", XYZ),
    ("gesture", None), ("axis_lock", None), ("gripper_cmd", None), ("lhand", RPY),
    ("orient_offset", RPY), ("clutch", None),
])


@dataclass(slots=True)
class ServoTickRecord(_Record):
    tick_idx: int = 0
    t_scheduled_ns: int = None
    t_send_start_ns: int = None
    t_send_end_ns: int = None
    goal: list = _nones(3)
    cmd: list = _nones(6)
    ret_code: int = None
    error_code: int = None
    warn_code: int = None
    status: str = None

    STREAM = "servo"


ServoTickRecord.COLUMNS = _columns([
    ("tick_idx", None), ("t_scheduled_ns", None), ("t_send_start_ns", None),
    ("t_send_end_ns", None), ("goal", XYZ), ("cmd", XYZ + RPY), ("ret_code", None),
    ("error_code", None), ("warn_code", None), ("status", None),
])


@dataclass(slots=True)
class RobotFastRecord(_Record):
    t_recv_ns: int = 0
    backend: str = ""
    motion_state: int = None
    mode: int = None
    cmd_cache: int = None
    joints: list = _nones(6)
    tcp: list = _nones(6)
    tau: list = _nones(6)

    STREAM = "robot_fast"


RobotFastRecord.COLUMNS = _columns([
    ("t_recv_ns", None), ("backend", None), ("motion_state", None), ("mode", None),
    ("cmd_cache", None), ("j", JOINTS), ("tcp", XYZ + RPY), ("tau", JOINTS),
])
# The joint columns are j1..j6 and tau1..tau6 (no underscore), matching the documented schema.
RobotFastRecord.COLUMNS = tuple(
    c.replace("j_", "j").replace("tau_", "tau") for c in RobotFastRecord.COLUMNS)


@dataclass(slots=True)
class RobotRichRecord(_Record):
    t_recv_ns: int = 0
    error_code: int = None
    warn_code: int = None
    temp: list = _nones(6)
    current: list = _nones(6)
    voltage: list = _nones(6)
    planned_tcp_speed: float = None
    cmd_counter: int = None
    gpio_state: int = None
    gpio_error: int = None
    servo_error: list = _nones(6)
    is_simulation: bool = None

    STREAM = "robot_rich"


RobotRichRecord.COLUMNS = _columns([
    ("t_recv_ns", None), ("error_code", None), ("warn_code", None), ("temp", [f"j{i}" for i in JOINTS]),
    ("current", [f"j{i}" for i in JOINTS]), ("voltage", [f"j{i}" for i in JOINTS]),
    ("planned_tcp_speed", None), ("cmd_counter", None), ("gpio_state", None), ("gpio_error", None),
    ("servo_error", [f"j{i}" for i in JOINTS]), ("is_simulation", None),
])


@dataclass(slots=True)
class EventRecord(_Record):
    t_ns: int = 0
    kind: str = ""
    detail_json: str = "{}"

    STREAM = "events"


EventRecord.COLUMNS = ("t_ns", "kind", "detail_json")

EVENT_KINDS = (
    "session_start", "session_stop", "gripper_cmd", "halted", "reenable", "state_change", "error",
    "warn", "tracking_lost", "tracking_regained", "drops", "observer",
)

RECORD_TYPES = (FrameRecord, ServoTickRecord, RobotFastRecord, RobotRichRecord, EventRecord)
STREAMS = tuple(t.STREAM for t in RECORD_TYPES)

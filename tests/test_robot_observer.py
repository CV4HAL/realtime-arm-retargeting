"""Phase 2: report parser, error codes and the read-only robot observer."""
import ast
import csv
import json
import math
import re
import socket
import struct
import threading
import time
from pathlib import Path

import pytest

import fakes
from telemetry import codes
from telemetry.bus import TelemetryBus
from telemetry.report_parser import (FrameSplitter, TruncatedPacket, parse_develop, parse_normal,
                                     parse_rich)
from telemetry.robot_observer import RobotObserver, wait_for_packets

SRC = Path(__file__).resolve().parents[1] / "src"


# ---------------------------------------------------------------------------------------------
# Synthetic packets
# ---------------------------------------------------------------------------------------------

def make_packet(size=135, state=2, mode=1, cmd_cache=7, joints_rad=None, pose=None, tau=None,
                error=0, warn=0, temps=None, currents=None, voltages=None, counter=0, is_sim=1,
                version=b"v2.5.100"):
    buf = bytearray(size)
    struct.pack_into(">I", buf, 0, size)
    buf[4] = (mode << 4) | state
    struct.pack_into(">H", buf, 5, cmd_cache)
    struct.pack_into("<7f", buf, 7, *(joints_rad or [0.1 * i for i in range(7)]))
    struct.pack_into("<6f", buf, 35, *(pose or [250.0, -10.0, 200.0, math.pi, 0.0, 0.5]))
    struct.pack_into("<7f", buf, 59, *(tau or [1.5] * 7))
    if size >= 145:
        buf[87], buf[88], buf[89], buf[90] = 0xFF, 0xFF, error, warn
        struct.pack_into("<4f", buf, 115, 0.82, 0.0, 0.0, 48.0)
        buf[131] = buf[132] = 3
        struct.pack_into("<3f", buf, 133, 0.0, 0.0, -1.0)
    if size >= 417:
        buf[145], buf[146] = 9, 6
        buf[151:151 + len(version)] = version
        struct.pack_into(">7b", buf, 245, *(temps or [30, 31, 32, 33, 34, 35, 0]))
        struct.pack_into("<8f", buf, 252, 12.5, *([0.0] * 7))
        struct.pack_into(">I", buf, 284, counter)
        buf[314] = is_sim
        struct.pack_into(">7H", buf, 341, *(voltages or [4800] * 7))
        struct.pack_into("<7f", buf, 355, *(currents or [0.25] * 7))
    return bytes(buf)


# ---------------------------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------------------------

def test_manual_example_vectors():
    """Manual §2.1.6 worked example. The manual prints +3.1415927 for DB 0F 49 C0; as
    little-endian fp32 it is -3.1415927 (errata recorded in docs/dev/RECON.md)."""
    assert struct.unpack("<f", bytes([0x18, 0x00, 0x4F, 0x43]))[0] == 207.0003662109375
    assert struct.unpack("<f", bytes([0xDB, 0x0F, 0x49, 0xC0]))[0] == -3.1415927410125732
    assert struct.unpack("<f", bytes([0x08, 0x01, 0xE0, 0x42]))[0] == pytest.approx(112.002014)


def test_develop_packet_fields():
    p = parse_develop(make_packet(state=2, mode=1, cmd_cache=7))
    assert (p["length"], p["motion_state"], p["mode"], p["cmd_cache"]) == (135, 2, 1, 7)
    assert p["joints_deg"][1] == pytest.approx(math.degrees(0.1), rel=1e-6)
    assert p["tcp"][:3] == pytest.approx([250.0, -10.0, 200.0])
    assert p["tcp"][3] == pytest.approx(180.0, abs=1e-4) and p["tcp"][5] == pytest.approx(28.6479, abs=1e-3)
    assert p["tau"] == pytest.approx([1.5] * 7)


def test_normal_and_rich_packet_fields():
    n = parse_normal(make_packet(145, error=31, warn=11))
    assert (n["error_code"], n["warn_code"], n["collision_sensitivity"]) == (31, 11, 3)
    assert n["tcp_load"] == pytest.approx([0.82, 0, 0, 48])
    r = parse_rich(make_packet(574, counter=123456, temps=[-5, 40, 41, 42, 43, 44, 0]))
    assert r["temperatures"][:2] == [-5, 40], "temperatures are signed int8"
    assert r["voltages"][0] == pytest.approx(48.0) and r["currents"][0] == pytest.approx(0.25)
    assert r["cmd_counter"] == 123456 and r["version"] == "v2.5.100"
    assert r["planned_tcp_speed"] == pytest.approx(12.5) and r["is_simulation"] is True


def test_truncated_packets_raise_a_typed_error():
    with pytest.raises(TruncatedPacket):
        parse_develop(make_packet()[:60])
    with pytest.raises(TruncatedPacket):
        parse_rich(make_packet(145))


def test_splitter_reassembles_and_skips_garbage():
    a, b = make_packet(574, counter=1), make_packet(574, counter=2)
    splitter = FrameSplitter()
    stream = b"\x00\x00\x00\x05junk" + a + b
    packets = []
    for i in range(0, len(stream), 37):  # arbitrary TCP chunking
        packets += splitter.feed(stream[i:i + 37])
    assert packets == [a, b]
    assert splitter.dropped > 0
    # once the length is known, a cut-short packet is skipped and the stream recovers,
    # and the cut bytes are never emitted as a packet
    c = make_packet(574, counter=3)
    assert splitter.feed(c[:10] + bytes([0xFF]) * 3 + c) == [c]
    assert splitter.expected == 574
    # a packet left incomplete when the connection closes is counted, not raised
    assert splitter.feed(c[:300]) == []
    before = splitter.dropped
    assert splitter.close() == 300 and splitter.dropped == before + 300  # bytes, not packets


def test_parser_matches_sdk_parser_on_captured_frames():
    """Cross-check against the SDK's own ctypes layout of the same bytes."""
    report = pytest.importorskip("xarm.x3.report")
    packet = make_packet(574, error=31, warn=11, counter=4242, temps=[21, 22, 23, 24, 25, 26, 0],
                         currents=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.0],
                         voltages=[4810, 4820, 4830, 4840, 4850, 4860, 0])
    sdk = report.ReportDataStructure.create(30002)
    sdk.update(packet)
    ours = parse_rich(packet)
    assert ours["error_code"] == sdk.error_code and ours["warn_code"] == sdk.warn_code
    assert (ours["motion_state"], ours["mode"], ours["cmd_cache"]) == (sdk.state, sdk.mode, sdk.cmd_num)
    sdk_pose = sdk._actual_tcp_pose.to_list()
    assert ours["tcp"][:3] == pytest.approx(sdk_pose[:3], abs=1e-4)
    assert ours["tcp"][3:] == pytest.approx([math.degrees(v) for v in sdk_pose[3:]], abs=1e-4)
    assert ours["joints_deg"] == pytest.approx([math.degrees(v) for v in sdk._actual_joint_angle.to_list()], abs=1e-4)
    assert ours["temperatures"] == sdk._temperatures.to_list()
    assert ours["cmd_counter"] == sdk.counter
    assert ours["planned_tcp_speed"] == pytest.approx(sdk.target_tcp_speed, abs=1e-5)
    assert ours["voltages"] == pytest.approx([v / 100 for v in sdk._joint_voltages.to_list()], abs=1e-6)
    assert ours["currents"] == pytest.approx(sdk._joint_currents.to_list(), abs=1e-6)


# ---------------------------------------------------------------------------------------------
# Codes
# ---------------------------------------------------------------------------------------------

def test_codes_from_the_manual():
    assert codes.error_label(31) == "C31 Collision Caused Abnormal Current"
    assert codes.describe("S", 23) == "S23 Large Motor Position Deviation"
    assert codes.describe("C", 35) == "C35 Safety Boundary Limit"
    assert codes.warn_label(11).startswith("W11 Buffer overflow")
    assert codes.describe("G", 9) == "G9 Gripper Current Detection Error"
    assert codes.error_label(0) == "OK" and codes.warn_label(0) == "OK"
    assert "not in the manual table" in codes.error_label(250)


def test_codes_agree_with_sdk_titles():
    x_code = pytest.importorskip("xarm.core.config.x_code")
    for number, title in codes.CONTROLLER_ERRORS.items():
        sdk = x_code.ControllerErrorCodeMap.get(number)
        if sdk is not None and number != 29:
            assert sdk["en"]["title"].replace("xArm Controller", "Control Box").lower() == title.lower()
    for number, title in codes.SERVO_ERRORS.items():
        sdk = x_code.ServoCodeMap.get(number)
        if sdk is not None:
            assert sdk["en"]["title"].strip() == title


# ---------------------------------------------------------------------------------------------
# Read-only guarantee
# ---------------------------------------------------------------------------------------------

class ReadOnlyArm:
    """Wraps an arm; raises on anything that is not a cached attribute or a callback
    registration. Even `get_*` methods are refused: most send a command on port 502, which
    shares the lock with set_servo_cartesian (docs/dev/RECON.md (f))."""

    def __init__(self, arm):
        object.__setattr__(self, "_arm", arm)
        object.__setattr__(self, "accessed", [])

    def __getattr__(self, name):
        self.accessed.append(name)
        if name in fakes.FakeArm.READ_ONLY:
            return getattr(self._arm, name)
        raise AssertionError(f"telemetry touched a non-read attribute of the arm: {name}")

    def __setattr__(self, name, value):
        raise AssertionError(f"telemetry tried to set arm.{name}")


class CallbackArm(fakes.FakeArm):
    is_simulation_robot = True
    temperatures = [0] * 7
    currents = [0.0] * 7
    voltages = [0.0] * 7
    joints_torque = [0.0] * 7
    realtime_tcp_speed = 0.0
    default_is_radian = False

    def __init__(self):
        super().__init__()
        self.callbacks = []

    def register_report_callback(self, callback=None, **kwargs):
        self.callbacks.append(callback)
        return True

    def release_report_callback(self, callback=None):
        self.callbacks.remove(callback)
        return True


def test_sdk_callback_backend_is_read_only():
    arm = CallbackArm()
    guarded = ReadOnlyArm(arm)
    bus = TelemetryBus(record=False)
    observer = RobotObserver(bus, "127.0.0.1", backend="sdk_callback", arm=guarded).start()
    assert len(arm.callbacks) == 1
    for i in range(5):
        arm.callbacks[0]({"cartesian": [250.0 + i, 0, 200, 180, 0, 0], "joints": [0] * 7,
                          "error_code": 31 if i == 3 else 0, "warn_code": 0, "state": 1,
                          "cmdnum": i})
    observer.stop()
    assert arm.callbacks == []
    assert arm.calls == [], "the observer sent commands to the arm"
    assert len(bus.recent("robot_fast")) == 5 and len(bus.recent("robot_rich")) == 5
    assert bus.recent("robot_rich")[-1].is_simulation is True
    errors = [e for e in bus.recent("events") if e.kind == "error"]
    assert len(errors) == 2, "start at 0 is not an event; 0->31 and 31->0 are"
    assert "C31 Collision Caused Abnormal Current" in errors[0].detail_json


SIM_HANDLE_CALLS = {"reset", "emergency_stop"}


def _sim_handle_call(func):
    """`self.sim.reset()` / `self.sim.emergency_stop()` in the shell act on the MuJoCo
    simulation's SimHandle (--sim only), never on a robot: the one allowed exception."""
    target = func.value
    return (func.attr in SIM_HANDLE_CALLS and isinstance(target, ast.Attribute)
            and target.attr == "sim")


def test_telemetry_source_never_calls_robot_writes():
    """Static guarantee: no telemetry, UI or analysis module calls a controller write."""
    # get_* too: those are commands on the controller's command port, which shares a lock with
    # set_servo_cartesian (docs/dev/RECON.md (f)). Telemetry only reads the report streams.
    prefix = re.compile(r"^(set_|move_|clean_|motion_enable|open_|close_|stop_|emergency|reset|"
                        r"vc_|save_|load_|config_|calibrate|start_|run_|send_|get_)")
    xarm_api = pytest.importorskip("xarm.wrapper").XArmAPI
    writes = {name for name in dir(xarm_api) if prefix.match(name)}
    assert {"set_servo_cartesian", "set_mode", "set_state", "motion_enable", "clean_error",
            "move_gohome", "open_lite6_gripper", "set_tgpio_digital", "get_position",
            "get_err_warn_code"} <= writes
    offenders = []
    for folder in ("telemetry", "ui", "analysis"):
        for path in sorted((SRC / folder).rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    if node.func.attr in writes and not _sim_handle_call(node.func):
                        offenders.append(f"{path.name}:{node.lineno} {node.func.attr}")
    assert offenders == []


# ---------------------------------------------------------------------------------------------
# raw_socket backend against a fake controller
# ---------------------------------------------------------------------------------------------

class FakeReportServer:
    """Streams packets on a localhost port, like the controller's report ports."""

    def __init__(self, packets, rate_hz, chunk=None):
        self.packets = packets
        self.period = 1.0 / rate_hz
        self.chunk = chunk
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(2)
        self.port = self.sock.getsockname()[1]
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self):
        self.sock.settimeout(0.2)
        while not self.stop_event.is_set():
            try:
                conn, _ = self.sock.accept()
            except OSError:
                continue
            with conn:
                for packet in self.packets:
                    if self.stop_event.is_set():
                        break
                    try:
                        if self.chunk:
                            for i in range(0, len(packet), self.chunk):
                                conn.sendall(packet[i:i + self.chunk])
                        else:
                            conn.sendall(packet)
                    except OSError:
                        break
                    time.sleep(self.period)

    def close(self):
        self.stop_event.set()
        self.sock.close()
        self.thread.join(timeout=2)


def test_raw_socket_backend_reads_both_streams_and_decodes_errors():
    fast = FakeReportServer([make_packet(135, cmd_cache=i % 5) for i in range(400)], 200, chunk=50)
    rich = FakeReportServer([make_packet(574, error=31 if i >= 3 else 0) for i in range(40)], 50)
    bus = TelemetryBus(record=False)
    observer = RobotObserver(bus, "127.0.0.1", ports={"develop": fast.port, "rich": rich.port}).start()
    try:
        assert wait_for_packets(observer, 10, timeout=5)
        time.sleep(0.3)
    finally:
        observer.stop()
        fast.close()
        rich.close()
    assert all(r.truncated == 0 for r in observer.readers)
    fast_records = bus.recent("robot_fast")
    stamps = [r.t_recv_ns for r in fast_records]
    assert stamps == sorted(stamps) and fast_records[0].backend == "raw_socket"
    assert fast_records[-1].tcp[0] == pytest.approx(250.0)
    errors = [e for e in bus.recent("events") if e.kind == "error"]
    assert errors and '"code": 31' in errors[-1].detail_json
    assert observer.summary()["firmware"] == "v2.5.100"


def test_raw_socket_backend_counts_truncated_packets_and_keeps_going():
    good = make_packet(135)
    cut = good[:60]  # a packet cut short on the wire, followed by good ones
    server = FakeReportServer([good, cut, good, good] * 20, 200)
    bus = TelemetryBus(record=False)
    observer = RobotObserver(bus, "127.0.0.1", ports={"develop": server.port, "rich": 1}).start()
    try:
        deadline = time.monotonic() + 5
        while observer.readers[0].packets < 40 and time.monotonic() < deadline:
            time.sleep(0.02)
    finally:
        observer.stop()
        server.close()
    assert observer.readers[0].packets >= 40
    assert observer.readers[0].truncated >= 1


def test_raw_socket_backend_reconnects_after_the_controller_drops():
    server = FakeReportServer([make_packet(135)] * 5, 100)  # closes after 5 packets
    bus = TelemetryBus(record=False)
    observer = RobotObserver(bus, "127.0.0.1", ports={"develop": server.port, "rich": 1}).start()
    try:
        deadline = time.monotonic() + 6
        while observer.readers[0].reconnects < 1 and time.monotonic() < deadline:
            time.sleep(0.05)
        deadline = time.monotonic() + 6
        while observer.readers[0].packets < 10 and time.monotonic() < deadline:
            time.sleep(0.05)
    finally:
        observer.stop()
        server.close()
    assert observer.readers[0].reconnects >= 1 and observer.readers[0].packets >= 10
    kinds = [e.kind for e in bus.recent("events")]
    assert "observer" in kinds


def test_observer_records_reach_csv(tmp_path):
    from telemetry.session import Telemetry

    fast = FakeReportServer([make_packet(135)] * 100, 200)
    tel = Telemetry(record=True, root=tmp_path)
    tel.attach_observer(RobotObserver(tel.bus, "127.0.0.1", ports={"develop": fast.port, "rich": 1}))
    wait_for_packets(type("O", (), {"readers": tel.observer.readers[:1]})(), 20, timeout=5)
    tel.close()
    fast.close()
    with open(tel.session.path / "robot_fast.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) >= 20 and rows[0]["j1"] != "" and float(rows[0]["tcp_x"]) == pytest.approx(250.0)
    _ = ast  # keep the import used when the static test is deselected


def test_routine_motion_state_toggles_are_not_events():
    from telemetry.robot_observer import _Transitions

    bus = TelemetryBus(record=False)
    t = _Transitions(bus)
    for state in (5, 2, 1, 2, 1, 2, 1, 2, 4, 2):
        t.update(0, motion_state=state)
    t.update(0, mode=0)
    t.update(0, mode=1)
    changes = [e.detail_json for e in bus.recent("events")]
    assert len(changes) == 4  # 5->2, 2->4, 4->2, mode 0->1


# ---------------------------------------------------------------------------------------------
# Review fixes: event accuracy (H2), stamps (H2.6), stalls (L1)
# ---------------------------------------------------------------------------------------------

def observer_events(bus):
    return [json.loads(e.detail_json) for e in bus.recent("events") if e.kind == "observer"]


def test_observer_logs_connections_and_no_outage_on_its_own_stop():
    server = FakeReportServer([make_packet(135)] * 200, 200)
    bus = TelemetryBus(record=False)
    observer = RobotObserver(bus, "127.0.0.1", ports={"develop": server.port, "rich": 1}).start()
    try:
        wait_for_packets(type("O", (), {"readers": observer.readers[:1]})(), 10, timeout=5)
    finally:
        observer.stop()
        server.close()
    fast = [e for e in observer_events(bus) if e.get("port") == server.port]
    assert {"status": "connected", "port": server.port, "reconnects": 0} in fast
    assert not any(e["status"] == "disconnected" for e in fast), fast


def test_observer_logs_a_reconnect():
    server = FakeReportServer([make_packet(135)] * 5, 100)  # closes after 5 packets
    bus = TelemetryBus(record=False)
    observer = RobotObserver(bus, "127.0.0.1", ports={"develop": server.port, "rich": 1}).start()
    try:
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline and not any(
                e["status"] == "reconnected" for e in observer_events(bus)):
            time.sleep(0.05)
    finally:
        observer.stop()
        server.close()
    statuses = [e["status"] for e in observer_events(bus) if e.get("port") == server.port]
    assert "disconnected" in statuses and "reconnected" in statuses


def test_a_packet_is_emitted_by_the_recv_that_completes_it():
    a, b = make_packet(135, cmd_cache=1), make_packet(135, cmd_cache=2)
    splitter = FrameSplitter()
    assert splitter.feed(a + b) == [a, b]
    c, d = make_packet(135, cmd_cache=3), make_packet(135, cmd_cache=4)
    assert splitter.feed(c + d[:3]) == [c], "the next header is cut short, but its start matches"
    assert splitter.feed(d[3:]) == [d]


def test_a_change_of_packet_length_does_not_stall_the_stream():
    splitter = FrameSplitter()
    assert len(splitter.feed(make_packet(87) * 3)) == 3
    out = []
    for _ in range(40):
        out += splitter.feed(make_packet(135))
    assert len(out) >= 20 and splitter.expected == 135 and splitter.resets == 1

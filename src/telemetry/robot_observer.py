"""RobotObserver: read-only view of the controller's report streams.

Two backends (decision and evidence in docs/dev/RECON.md):

raw_socket (default)  own TCP sockets to 30003 (100 Hz) and 30002 (5 Hz), parsed with
                      report_parser. Needed for the 100 Hz stream: XArmAPI only opens 30002 by
                      default, and switching its report_type to 'real' would stop it refreshing
                      error_code, which servo_loop reads every tick. That would change control.
sdk_callback          register_report_callback on the existing XArmAPI. No extra connection, but
                      only 5 Hz (the SDK's own 30002 stream). Kept for cross-validation.

This module never calls a method that writes to the controller. tests/test_robot_observer.py runs
it behind a proxy that raises on anything that is not a read or a callback registration.
"""
import math
import socket
import threading
import time

from telemetry import codes
from telemetry.clock import now_ns
from telemetry.records import RobotFastRecord, RobotRichRecord
from telemetry.report_parser import FrameSplitter, TruncatedPacket, parse_develop, parse_rich

FAST_PORT = 30003
RICH_PORT = 30002
CONNECT_TIMEOUT_S = 2.0
RECV_TIMEOUT_S = 1.0
BACKOFF_S = (0.5, 1.0, 2.0, 5.0)
ROUTINE_MOTION_STATES = {1, 2}  # 1 = in motion, 2 = ready (SDK state values)


class _Transitions:
    """Turns successive report values into events (only on change)."""

    def __init__(self, bus):
        self.bus = bus
        self.last = {}

    def update(self, t_ns, **values):
        for key, value in values.items():
            if value is None:
                continue
            old = self.last.get(key)
            if old == value:
                continue
            self.last[key] = value
            if old is None and value == 0 and key in ("error_code", "warn_code"):
                continue  # the first report says "no error": not an event
            if key == "error_code":
                self.bus.event("error", t_ns=t_ns, code=value, previous=old,
                               label=codes.error_label(value))
                self.bus.update_state(robot_error=value, robot_error_label=codes.error_label(value))
            elif key == "warn_code":
                self.bus.event("warn", t_ns=t_ns, code=value, previous=old,
                               label=codes.warn_label(value))
                self.bus.update_state(robot_warn=value, robot_warn_label=codes.warn_label(value))
            elif old is not None:
                # In servo mode the motion state toggles 1 (moving) <-> 2 (ready) many times a
                # second; that is already in robot_fast.csv at 100 Hz. Only the other transitions
                # (pause, stop, error states) are events.
                if key == "motion_state" and {old, value} <= ROUTINE_MOTION_STATES:
                    continue
                self.bus.event("state_change", t_ns=t_ns, source="controller", field=key,
                               value=value, previous=old)


def fast_record(parsed, t_ns, backend):
    return RobotFastRecord(
        t_recv_ns=t_ns, backend=backend, motion_state=parsed["motion_state"],
        mode=parsed["mode"], cmd_cache=parsed["cmd_cache"], joints=parsed["joints_deg"][:6],
        tcp=parsed["tcp"], tau=parsed["tau"][:6])


def rich_record(parsed, t_ns):
    servo = parsed["servo_codes"]
    return RobotRichRecord(
        t_recv_ns=t_ns, error_code=parsed["error_code"], warn_code=parsed["warn_code"],
        temp=parsed["temperatures"][:6], current=parsed["currents"][:6],
        voltage=parsed["voltages"][:6], planned_tcp_speed=parsed["planned_tcp_speed"],
        cmd_counter=parsed["cmd_counter"], gpio_state=parsed["gpio_state"],
        gpio_error=parsed["gpio_error"], servo_error=[servo[2 * i + 1] for i in range(6)],
        is_simulation=parsed["is_simulation"])


class _StreamReader(threading.Thread):
    def __init__(self, observer, port, kind):
        super().__init__(name=f"telemetry-report-{port}", daemon=True)
        self.observer = observer
        self.port = port
        self.kind = kind
        self.packets = 0
        self.truncated = 0      # packets cut short or unparseable
        self.bytes_skipped = 0  # bytes discarded while resynchronising
        self.resyncs = 0        # times the expected packet length had to be learnt again
        self.handler_errors = 0
        self.reconnects = 0
        self.sock = None

    def run(self):
        attempt = 0
        while not self.observer.stop_event.is_set():
            try:
                self.sock = socket.create_connection((self.observer.ip, self.port),
                                                     timeout=CONNECT_TIMEOUT_S)
                self.sock.settimeout(RECV_TIMEOUT_S)
                attempt = 0
                self.observer.bus.event("observer", port=self.port,
                                        status="reconnected" if self.reconnects else "connected",
                                        reconnects=self.reconnects)
                self._read(self.sock)
            except OSError as exc:
                if not self.observer.stop_event.is_set():  # our own stop() is not an outage
                    self.observer.bus.event("observer", port=self.port, status="disconnected",
                                            reason=type(exc).__name__)
            finally:
                if self.sock is not None:
                    try:
                        self.sock.close()
                    except OSError:
                        pass
                    self.sock = None
            if self.observer.stop_event.is_set():
                break
            self.reconnects += 1
            self.observer.stop_event.wait(BACKOFF_S[min(attempt, len(BACKOFF_S) - 1)])
            attempt += 1

    def _read(self, sock):
        splitter = FrameSplitter()
        while not self.observer.stop_event.is_set():
            try:
                data = sock.recv(65536)
            except socket.timeout:
                continue
            t_ns = now_ns()
            if not data:
                if splitter.close():
                    self.truncated += 1
                self._count(splitter)
                raise ConnectionError("report socket closed")
            for packet in splitter.feed(data):
                try:
                    self.observer.handle(self.kind, packet, t_ns)
                    self.packets += 1
                except TruncatedPacket:
                    self.truncated += 1
                except Exception as exc:  # a parser bug must not end the stream silently
                    self.handler_errors += 1
                    if self.handler_errors == 1 or self.handler_errors % 1000 == 0:
                        self.observer.bus.event("observer", port=self.port, status="handler_error",
                                                reason=repr(exc), count=self.handler_errors)
            self._count(splitter)

    def _count(self, splitter):
        self.truncated += splitter.discards
        splitter.discards = 0
        self.bytes_skipped += splitter.dropped
        splitter.dropped = 0
        self.resyncs += splitter.resets
        splitter.resets = 0

    def stop(self):
        sock = self.sock
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


class RobotObserver:
    def __init__(self, bus, ip, backend="raw_socket", arm=None, ports=None):
        if backend not in ("raw_socket", "sdk_callback"):
            raise ValueError(f"unknown observer backend {backend!r}")
        if backend == "sdk_callback" and arm is None:
            raise ValueError("sdk_callback needs the connected XArmAPI")
        self.bus = bus
        self.ip = ip
        self.backend = backend
        self.arm = arm
        self.stop_event = threading.Event()
        self.transitions = _Transitions(bus)
        self.readers = []
        self.ports = {"develop": FAST_PORT, "rich": RICH_PORT, **(ports or {})}
        self.callbacks = 0
        self.firmware = None
        self._callback = None

    # -- lifecycle --------------------------------------------------------------------------
    def start(self):
        if self.backend == "raw_socket":
            self.readers = [_StreamReader(self, self.ports["develop"], "develop"),
                            _StreamReader(self, self.ports["rich"], "rich")]
            for reader in self.readers:
                reader.start()
        else:
            self._callback = self._on_sdk_report
            self.arm.register_report_callback(self._callback)
        self.bus.event("observer", backend=self.backend, status="started")
        return self

    def stop(self):
        self.stop_event.set()
        if self._callback is not None and self.arm is not None:
            try:
                self.arm.release_report_callback(self._callback)
            except Exception:
                pass
            self._callback = None
        for reader in self.readers:
            reader.stop()
        for reader in self.readers:
            reader.join(timeout=2.0)

    def summary(self):
        return {
            "observer_backend": self.backend,
            "firmware": self.firmware,
            "streams": {r.port: {"packets": r.packets, "truncated": r.truncated,
                                 "bytes_skipped": r.bytes_skipped, "resyncs": r.resyncs,
                                 "handler_errors": r.handler_errors,
                                 "reconnects": r.reconnects} for r in self.readers},
            "sdk_callbacks": self.callbacks,
        }

    # -- raw_socket -------------------------------------------------------------------------
    def handle(self, kind, packet, t_ns):
        if kind == "develop":
            parsed = parse_develop(packet)
            self.bus.put(fast_record(parsed, t_ns, "raw_socket"))
            self.transitions.update(t_ns, motion_state=parsed["motion_state"], mode=parsed["mode"])
            self.bus.update_state(robot_tcp=parsed["tcp"], robot_state=parsed["motion_state"],
                               robot_mode=parsed["mode"], robot_cmd_cache=parsed["cmd_cache"],
                               robot_t_ns=t_ns)
        else:
            parsed = parse_rich(packet)
            self.firmware = self.firmware or parsed["version"]
            self.bus.put(rich_record(parsed, t_ns))
            self.transitions.update(t_ns, error_code=parsed["error_code"],
                                    warn_code=parsed["warn_code"])
            self.bus.update_state(robot_temps=parsed["temperatures"][:6],
                               robot_currents=parsed["currents"][:6],
                               robot_is_simulation=parsed["is_simulation"],
                               robot_firmware=parsed["version"])

    # -- sdk_callback -----------------------------------------------------------------------
    def _on_sdk_report(self, msg):
        """Runs on the SDK report thread: keep it to attribute reads and one bus put."""
        t_ns = now_ns()
        self.callbacks += 1
        arm = self.arm
        cart = list(msg.get("cartesian") or [None] * 6)
        joints = list(msg.get("joints") or [None] * 7)
        if not getattr(arm, "default_is_radian", False):
            tcp, joints_deg = cart, joints
        else:
            tcp = cart[:3] + [math.degrees(v) for v in cart[3:6]]
            joints_deg = [math.degrees(v) for v in joints]
        self.bus.put(RobotFastRecord(
            t_recv_ns=t_ns, backend="sdk_callback", motion_state=msg.get("state"),
            mode=getattr(arm, "mode", None), cmd_cache=msg.get("cmdnum"),
            joints=joints_deg[:6], tcp=tcp[:6], tau=list(getattr(arm, "joints_torque", None) or [None] * 6)[:6]))
        self.bus.put(RobotRichRecord(
            t_recv_ns=t_ns, error_code=msg.get("error_code"), warn_code=msg.get("warn_code"),
            temp=list(getattr(arm, "temperatures", None) or [None] * 6)[:6],
            current=list(getattr(arm, "currents", None) or [None] * 6)[:6],
            voltage=list(getattr(arm, "voltages", None) or [None] * 6)[:6],
            planned_tcp_speed=getattr(arm, "realtime_tcp_speed", None),
            is_simulation=getattr(arm, "is_simulation_robot", None)))
        self.transitions.update(t_ns, error_code=msg.get("error_code"),
                                warn_code=msg.get("warn_code"), motion_state=msg.get("state"))
        self.bus.update_state(robot_tcp=tcp[:6], robot_state=msg.get("state"), robot_t_ns=t_ns)


def wait_for_packets(observer, minimum=1, timeout=3.0):
    """Test/diagnostic helper: block until every raw reader has seen `minimum` packets."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if all(r.packets >= minimum for r in observer.readers):
            return True
        time.sleep(0.02)
    return False

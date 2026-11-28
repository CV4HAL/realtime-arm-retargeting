"""Parser for the controller's automatic report streams (Lite 6 Developer Manual §2.1.6).

Offsets are 0-based slices. Every one was checked against xArm-Python-SDK 1.18.4
(x3/base.py __handle_report_real/normal/rich) and against packets captured from the simulator:
see docs/dev/RECON.md. Byte order: the length, the command counters and the voltages are
big-endian integers; every float is little-endian fp32. Angles arrive in radians.

Stream        port   rate    packet bytes (simulator)
DEVELOP/real  30003  100 Hz  135  (87 + 48 bytes of force-torque values)
NORMAL        30001    5 Hz  145
RICH          30002    5 Hz  574

The reports carry no timestamp of their own (bytes 1-4 are the length), so they are stamped when
the host receives them.
"""
import math
import struct

DEVELOP_MIN = 87
NORMAL_MIN = 145
RICH_MIN = 417


class TruncatedPacket(ValueError):
    pass


def _f32(buf, start, count):
    return list(struct.unpack_from(f"<{count}f", buf, start))


def _u16be(buf, start, count):
    return list(struct.unpack_from(f">{count}H", buf, start))


def length_of(buf):
    return struct.unpack_from(">I", buf, 0)[0]


def parse_develop(buf):
    """Fields shared by all three streams (the first 87 bytes)."""
    if len(buf) < DEVELOP_MIN:
        raise TruncatedPacket(f"{len(buf)} < {DEVELOP_MIN} bytes")
    status = buf[4]
    pose = _f32(buf, 35, 6)
    return {
        "length": length_of(buf),
        "motion_state": status & 0x0F,
        "mode": status >> 4,
        "cmd_cache": struct.unpack_from(">H", buf, 5)[0],
        "joints_deg": [math.degrees(v) for v in _f32(buf, 7, 7)],
        "tcp": pose[:3] + [math.degrees(v) for v in pose[3:]],
        "tau": _f32(buf, 59, 7),
    }


def parse_normal(buf):
    out = parse_develop(buf)
    if len(buf) < NORMAL_MIN:
        raise TruncatedPacket(f"{len(buf)} < {NORMAL_MIN} bytes")
    out.update({
        "mt_brake": buf[87],
        "mt_able": buf[88],
        "error_code": buf[89],
        "warn_code": buf[90],
        "tcp_offset": _f32(buf, 91, 6),
        "tcp_load": _f32(buf, 115, 4),
        "collision_sensitivity": buf[131],
        "teach_sensitivity": buf[132],
        "gravity": _f32(buf, 133, 3),
    })
    return out


def parse_rich(buf):
    out = parse_normal(buf)
    if len(buf) < RICH_MIN:
        raise TruncatedPacket(f"{len(buf)} < {RICH_MIN} bytes")
    speeds = _f32(buf, 252, 8)
    out.update({
        "arm_type": buf[145],
        "axis": buf[146],
        "version": bytes(buf[151:181]).split(b"\x00", 1)[0].decode("ascii", "replace"),
        "servo_codes": list(buf[229:245]),
        "temperatures": list(struct.unpack_from(">7b", buf, 245)),
        "planned_tcp_speed": speeds[0],
        "planned_joint_speeds": speeds[1:],
        "cmd_counter": struct.unpack_from(">I", buf, 284)[0],
        "is_simulation": bool(buf[314]),
        "voltages": [v / 100.0 for v in _u16be(buf, 341, 7)],
        "currents": _f32(buf, 355, 7),
        "gpio_state": buf[383],
        "gpio_error": buf[384],
    })
    return out


PARSERS = {"develop": parse_develop, "normal": parse_normal, "rich": parse_rich}


class FrameSplitter:
    """Splits a TCP byte stream into length-prefixed report packets.

    Report sizes are fixed per stream (the largest the SDK knows is 587 bytes), so the first packet
    fixes the expected length. A declared length outside [87, MAX_LEN] or different from the
    expected one is treated as corruption: one byte is discarded and counted, and the splitter
    resynchronises instead of raising or waiting forever for a bogus length.
    """

    MAX_LEN = 1024
    STALL_BYTES = 2 * MAX_LEN  # skipped without a packet: forget the expected length

    def __init__(self):
        self.buffer = bytearray()
        self.dropped = 0  # bytes skipped (corruption or a cut packet)
        self.expected = None
        self.skipped_since_packet = 0
        self.resets = 0
        self.discards = 0  # runs of skipped bytes: about one per cut or corrupt packet

    def _skip(self):
        if self.skipped_since_packet == 0:
            self.discards += 1
        del self.buffer[0]
        self.dropped += 1
        self.skipped_since_packet += 1
        if self.expected is not None and self.skipped_since_packet > self.STALL_BYTES:
            # The packet size may have changed: learn it again instead of skipping forever.
            self.expected = None
            self.resets += 1
            self.skipped_since_packet = 0

    def _next_header_prefix_ok(self, offset):
        """The 1-4 bytes after a packet are the start of the next length field."""
        if self.expected is None:
            return False
        head = struct.pack(">I", self.expected)
        tail = bytes(self.buffer[offset:])
        return head[:len(tail)] == tail

    def _plausible(self, size):
        if size < DEVELOP_MIN or size > self.MAX_LEN:
            return False
        return self.expected is None or size == self.expected

    def _header_ok(self, offset):
        size = struct.unpack_from(">I", self.buffer, offset)[0]
        status = self.buffer[offset + 4]
        return self._plausible(size) and (status & 0x0F) < 10 and (status >> 4) < 12

    def feed(self, data):
        self.buffer.extend(data)
        packets = []
        while len(self.buffer) >= 5:
            if not self._header_ok(0):
                self._skip()
                continue
            size = length_of(self.buffer)
            if len(self.buffer) < size:
                break
            rest = len(self.buffer) - size
            if 0 < rest < 5 and not self._next_header_prefix_ok(size):
                break  # wait until the next header is complete before trusting this one
            if rest >= 5 and not self._header_ok(size):
                self._skip()  # what follows is not a packet: this one is corrupt
                continue
            packets.append(bytes(self.buffer[:size]))
            del self.buffer[:size]
            self.expected = size
            self.skipped_since_packet = 0
        return packets

    def close(self):
        """Bytes left when the connection ends are an incomplete packet: count and discard."""
        leftover = len(self.buffer)
        self.buffer.clear()
        self.dropped += leftover
        return leftover

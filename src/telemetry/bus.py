"""TelemetryBus: the only thing the control threads touch. It never blocks.

Producers call `put(record)`. Rows go to a bounded queue; if it is full the record is dropped and
counted per stream, and the writer emits a `drops` event every second while drops keep happening.
Events have their own smaller queue, so a flood of 100 Hz rows cannot crowd them out, and the
events that matter most (`CRITICAL_EVENTS`) are never dropped: if even the event queue is full
they wait in an overflow list (a few per session, so it stays small). Every record is also
appended to a small per-stream ring buffer that live consumers read.

Camera frames never go through this bus: a frame is ~1 MB, so a slow consumer could hold GBs in
a queue sized for rows. Video (Corte B) gets its own bounded queue.
"""
import itertools
import json
import queue
import threading
from collections import deque

from telemetry.clock import now_ns
from telemetry.records import STREAMS, EventRecord

QUEUE_SIZE = 20000
EVENT_QUEUE_SIZE = 5000
CRITICAL_EVENTS = frozenset({"session_start", "session_stop", "halted", "reenable"})
RING_SIZE = {"frames": 300, "servo": 600, "robot_fast": 1500, "robot_rich": 60, "events": 200}


class TelemetryBus:
    def __init__(self, queue_size=QUEUE_SIZE, record=True, event_queue_size=EVENT_QUEUE_SIZE):
        self.queue = queue.Queue(maxsize=queue_size) if record else None
        self.event_queue = queue.Queue(maxsize=event_queue_size) if record else None
        self.overflow = deque()  # critical events that did not fit; drained first by the writer
        self.rings = {name: deque(maxlen=size) for name, size in RING_SIZE.items()}
        self.drops = {name: 0 for name in STREAMS}
        self.counts = {name: 0 for name in STREAMS}
        self.state = {}
        self._lock = threading.Lock()
        self._count_lock = threading.Lock()

    def put(self, record):
        stream = record.STREAM
        self.rings[stream].append(record)
        dropped = False
        if self.queue is not None:
            target = self.event_queue if stream == "events" else self.queue
            try:
                target.put_nowait(record)
            except queue.Full:
                if stream == "events" and record.kind in CRITICAL_EVENTS:
                    self.overflow.append(record)  # deque.append never blocks
                else:
                    dropped = True
        with self._count_lock:  # several producer threads: keep the counts exact
            self.counts[stream] += 1
            if dropped:
                self.drops[stream] += 1

    def event(self, kind, t_ns=None, **detail):
        self.put(EventRecord(t_ns if t_ns is not None else now_ns(), kind,
                             json.dumps(detail, sort_keys=True, default=_jsonable)))

    def update_state(self, **values):
        """Latest scalar state for live consumers (robot status, error labels, ...)."""
        with self._lock:
            self.state.update(values)

    def snapshot_state(self):
        with self._lock:
            return dict(self.state)

    def drop_counts(self):
        with self._count_lock:
            return dict(self.drops)

    def recent(self, stream, n=None):
        """Oldest-first copy of the last `n` records (all of them if n is None).

        Producers append from other threads; copying a deque that is being appended to can raise
        "deque mutated during iteration", so the copy is retried."""
        ring = self.rings[stream]
        for _ in range(5):
            try:
                if n is None or n >= len(ring):
                    return list(ring)
                out = list(itertools.islice(reversed(ring), n))
                out.reverse()
                return out
            except RuntimeError:
                continue
        return []

    def total_drops(self):
        return sum(self.drop_counts().values())


def _jsonable(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return str(value)

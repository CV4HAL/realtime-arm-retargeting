"""SessionWriter: one daemon thread that drains the bus into CSV files.

Flushes every FLUSH_S seconds and again on close, so a crash loses at most that much. It writes
nothing to the robot and never blocks a producer.
"""
import csv
import json
import queue
import threading
import time

from telemetry.clock import now_ns
from telemetry.records import RECORD_TYPES, EventRecord

FLUSH_S = 0.5
DROP_REPORT_S = 1.0


class SessionWriter:
    def __init__(self, bus, directory):
        self.bus = bus
        self.directory = directory
        self.files = {}
        self.writers = {}
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._loop, name="telemetry-writer", daemon=True)
        self.rows = {t.STREAM: 0 for t in RECORD_TYPES}
        self._reported_drops = {}
        self.error = None
        try:
            for record_type in RECORD_TYPES:
                handle = open(directory / f"{record_type.STREAM}.csv", "w", newline="", encoding="utf-8")
                self.files[record_type.STREAM] = handle
                writer = csv.writer(handle)
                writer.writerow(record_type.COLUMNS)
                self.writers[record_type.STREAM] = writer
        except BaseException:
            for handle in self.files.values():
                handle.close()
            raise

    def start(self):
        self.thread.start()
        return self

    def _loop(self):
        last_flush = last_drops = time.monotonic()
        try:
            while not self.stop_event.is_set():
                try:
                    item = self.bus.queue.get(timeout=0.1)
                except queue.Empty:
                    item = None
                if item is not None:
                    self._write(item)
                now = time.monotonic()
                if now - last_drops >= DROP_REPORT_S:
                    last_drops = now
                    self._report_drops()
                if now - last_flush >= FLUSH_S:
                    last_flush = now
                    self._flush()
            self._drain()
        except BaseException as exc:  # the writer must never die silently
            self.error = repr(exc)

    def _write(self, item):
        try:
            self.writers[item.STREAM].writerow(item.row())
            self.rows[item.STREAM] += 1
        except Exception as exc:  # a bad record must not kill the writer
            self.error = repr(exc)

    def _report_drops(self):
        drops = self.bus.drop_counts()
        changed = {k: v for k, v in drops.items() if v != self._reported_drops.get(k, 0)}
        if changed:
            self._reported_drops = dict(drops)
            # Written directly: the queue is what is full, so a queued drops event would be dropped too.
            self._write(EventRecord(now_ns(), "drops", json.dumps(drops, sort_keys=True)))

    def _flush(self):
        for handle in self.files.values():
            try:
                handle.flush()
            except OSError as exc:
                self.error = repr(exc)

    def _drain(self):
        while True:
            try:
                self._write(self.bus.queue.get_nowait())
            except queue.Empty:
                break
        self._flush()

    def close(self, timeout=5.0):
        """Stop, write everything still queued, close the files. Safe to call twice.

        If the thread does not stop in time the files are left open (closing them under a live
        writer would lose rows silently) and the problem is recorded in `error`."""
        if all(handle.closed for handle in self.files.values()):
            return
        if self.thread.is_alive():
            self.stop_event.set()
            self.thread.join(timeout=timeout)
            if self.thread.is_alive():
                self.error = self.error or f"writer thread did not stop within {timeout} s"
                return
        else:
            self._drain()
        self._report_drops()
        self._flush()
        for handle in self.files.values():
            if not handle.closed:
                handle.close()

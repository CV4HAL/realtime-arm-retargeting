"""ConsoleTee: keeps the last lines printed to stdout so the shell can show them (the [safety]
messages, for example) while they still reach the real console unchanged."""
import threading
import time
from collections import deque

LINES = 400


class ConsoleTee:
    def __init__(self, stream, size=LINES):
        self.stream = stream
        self.lines = deque(maxlen=size)  # (perf_counter_ns, text)
        self._partial = ""
        self._lock = threading.Lock()

    def write(self, data):
        n = self.stream.write(data)
        with self._lock:
            buf = self._partial + data
            *complete, self._partial = buf.split("\n")
            now = time.perf_counter_ns()
            for line in complete:
                line = line.rstrip("\r")
                if line.strip():
                    self.lines.append((now, line))
        return n

    def flush(self):
        self.stream.flush()

    def recent(self, n=None):
        with self._lock:
            items = list(self.lines)
        return items if n is None else items[-n:]

    def __getattr__(self, name):  # encoding, isatty, fileno, ... go to the real stream
        return getattr(self.stream, name)

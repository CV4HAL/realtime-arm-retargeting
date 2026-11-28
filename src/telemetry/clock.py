"""One monotonic clock for every timestamp in a session.

All `*_ns` columns come from `now_ns()` (time.perf_counter_ns). The anchor pairs that clock with
UTC once, at session start, so a monotonic stamp can be placed on a wall-clock timeline later.
"""
import time

now_ns = time.perf_counter_ns


def anchor():
    """Pair the monotonic clock with UTC. Two reads, closest pair kept to bound the skew."""
    best = None
    for _ in range(5):
        a = time.perf_counter_ns()
        utc = time.time_ns()
        b = time.perf_counter_ns()
        if best is None or (b - a) < best[2]:
            best = ((a + b) // 2, utc, b - a)
    perf, utc, skew = best
    return {"perf_ns": perf, "utc_ns": utc, "skew_ns": skew}


def seconds_to_ns(seconds):
    """Convert a perf_counter() float (same clock as perf_counter_ns) to integer ns."""
    return int(round(seconds * 1e9))

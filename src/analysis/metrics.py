"""Metrics computed from a recorded session. numpy only, so this runs in the default
environment and in CI.

Corte A has one metric, the vision-loop rate. The rest of the analysis (latency, accuracy,
gripper response) is Corte B.
"""
import csv
import json
from pathlib import Path

import numpy as np


def _to_float(value):
    if value == "" or value is None:
        return np.nan
    try:
        return float(value)
    except ValueError:
        return np.nan


def read_csv(path):
    """CSV -> dict of column -> numpy array (floats, NaN for empty) or list (text columns)."""
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        rows = list(reader)
    if header is None:
        return {}
    out = {}
    for i, name in enumerate(header):
        column = [r[i] if i < len(r) else "" for r in rows]
        numeric = [_to_float(v) for v in column]
        filled = [n for n, v in zip(numeric, column) if v != ""]
        if filled and all(np.isnan(n) for n in filled):
            out[name] = column  # text column
        else:
            out[name] = np.array(numeric, dtype=float)
    return out


def load_session(path):
    """session.json plus every stream CSV of a session folder (missing files give {})."""
    path = Path(path)
    session = {"path": path, "meta": json.loads((path / "session.json").read_text(encoding="utf-8"))}
    for stream in ("frames", "servo", "robot_fast", "robot_rich", "events"):
        file = path / f"{stream}.csv"
        session[stream] = read_csv(file) if file.exists() else {}
    return session


def summarize(values):
    """n, mean, sd, p5, p50, p95, min, max of the finite values (empty-safe)."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0}
    p5, p50, p95 = np.percentile(v, [5, 50, 95])
    return {"n": int(v.size), "mean": float(v.mean()),
            "sd": float(v.std(ddof=1)) if v.size > 1 else 0.0,
            "p5": float(p5), "p50": float(p50), "p95": float(p95),
            "min": float(v.min()), "max": float(v.max())}


def _rates_from_intervals(stamps_ns):
    """1/dt in Hz for consecutive stamps; non-positive or missing intervals are skipped."""
    t = np.asarray(stamps_ns, dtype=float)
    dt = np.diff(t) / 1e9
    dt = dt[np.isfinite(dt) & (dt > 0)]
    return 1.0 / dt


def vision_loop_rate(frames):
    """Vision-loop rates, one value per frame, in Hz:

    camera      1 / (t_grab_end[i] - t_grab_end[i-1])      how fast frames arrive
    processing  1 / (t_render_end[i] - t_grab_end[i])      what pose + map + draw alone would allow
    loop        1 / (t_grab_start[i] - t_grab_start[i-1])  the effective loop rate

    Each one is summarised with mean, SD, p5, p50 and p95. When a file is replayed without
    --realtime the camera figure is the file read speed, not a camera's.
    """
    if not frames or len(frames.get("t_grab_start_ns", [])) == 0:
        return {"camera": {"n": 0}, "processing": {"n": 0}, "loop": {"n": 0},
                "loop_overall_hz": None}
    grab_end = np.asarray(frames["t_grab_end_ns"], dtype=float)
    render = np.asarray(frames["t_render_end_ns"], dtype=float)
    proc_s = (render - grab_end) / 1e9
    proc_s = proc_s[np.isfinite(proc_s) & (proc_s > 0)]
    start = np.asarray(frames["t_grab_start_ns"], dtype=float)
    start = start[np.isfinite(start)]
    span_s = (start[-1] - start[0]) / 1e9 if start.size > 1 else 0.0
    return {
        "camera": summarize(_rates_from_intervals(grab_end)),
        "processing": summarize(1.0 / proc_s),
        "loop": summarize(_rates_from_intervals(start)),
        # Frames over elapsed time: the mean of 1/dt is not this when intervals vary.
        "loop_overall_hz": (start.size - 1) / span_s if span_s > 0 else None,
    }

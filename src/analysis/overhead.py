"""Gate 1 (iii) benchmark: what telemetry costs the vision loop.

    python src/analysis/overhead.py --clip <operator_clip.mp4> [--runs 5]

Runs the bridge in --dry-run over the clip, as fast as it goes (no --realtime), `--runs` times with
telemetry off and `--runs` times with --record, and reports the median
FPS of each condition and the loss. It then replays the MediaPipe results of the clip through the
per-frame instrumentation alone (stamps, FrameRecord, bus.put) and reports its p95 cost.

Pass criteria (CV4HAL-01): FPS loss <= 3 % and instrumentation p95 < 0.5 ms per frame. A clip
without a person exercises the wrong code paths, so the result only counts with a real operator.
"""
import argparse
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import cv2  # noqa: E402

import sim_bridge  # noqa: E402
from telemetry.bus import TelemetryBus  # noqa: E402
from telemetry.clock import now_ns  # noqa: E402
from telemetry.records import FrameRecord  # noqa: E402


def timed_run(argv):
    """Run the bridge once; return (frames shown, seconds between first and last frame)."""
    shown = []
    real_imshow = cv2.imshow

    def imshow(name, image):
        shown.append(time.perf_counter())
        real_imshow(name, image)

    cv2.imshow = imshow
    try:
        sim_bridge.run(sim_bridge.parse_args(argv))
    finally:
        cv2.imshow = real_imshow
    if len(shown) < 2:
        raise RuntimeError("the clip produced fewer than 2 frames")
    return len(shown), shown[-1] - shown[0]


def capture_results(clip, limit=None):
    """Run MediaPipe over the clip once and keep the results for the instrumentation replay."""
    cap = cv2.VideoCapture(str(clip))
    frames = []
    with sim_bridge.mp_holistic.Holistic(min_detection_confidence=0.5,
                                         min_tracking_confidence=0.5,
                                         model_complexity=1) as holistic:
        while limit is None or len(frames) < limit:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    cap.release()
    return frames


def instrumentation_cost(results, dual_hand):
    """Per-frame cost (ms) of exactly what run() adds when recording: 6 stamps, the record, put."""
    bus = TelemetryBus(queue_size=len(results) + 10)
    args = argparse.Namespace(dual_hand=dual_hand)
    clutch = sim_bridge.Clutch()
    target = sim_bridge.BOX_CENTER_MM.copy()
    costs = []
    for i, res in enumerate(results):
        t0 = time.perf_counter_ns()
        rec = FrameRecord(frame_idx=i, t_grab_start_ns=now_ns())
        rec.t_grab_end_ns = now_ns()
        rec.t_pose_end_ns = now_ns()
        rec.offset = [0.1, 0.2, 0.3]
        rec.target_raw = [250.0, 0.0, 200.0]
        rec.t_map_end_ns = now_ns()
        rec.t_goal_set_ns = now_ns()
        tracking = res.pose_landmarks is not None
        sim_bridge._fill_frame_record(rec, res, tracking, target, target, None, None, False,
                                      target * 0, clutch, args)
        rec.t_render_end_ns = now_ns()
        bus.put(rec)
        costs.append((time.perf_counter_ns() - t0) / 1e6)
    return costs


def percentile(values, q):
    ordered = sorted(values)
    k = (len(ordered) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--clip", required=True, help="video of a real operator")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--dual-hand", action="store_true")
    parser.add_argument("--out", default=None, help="write the result as JSON here")
    args = parser.parse_args(argv)
    clip = Path(args.clip)
    base = ["--dry-run", "--source", str(clip)] + (["--dual-hand"] if args.dual_hand else [])

    with tempfile.TemporaryDirectory() as tmp:
        on = base + ["--record", "--sessions-dir", tmp, "--tag", "overhead"]
        fps = {"off": [], "on": []}
        for _ in range(args.runs):
            for name, flags in (("off", base), ("on", on)):
                n, seconds = timed_run(flags)
                fps[name].append((n - 1) / seconds)

    med_off, med_on = statistics.median(fps["off"]), statistics.median(fps["on"])
    loss = (med_off - med_on) / med_off * 100.0
    costs = instrumentation_cost(capture_results(clip), args.dual_hand)
    p95 = percentile(costs, 0.95)
    result = {
        "clip": str(clip), "runs": args.runs,
        "fps_off": fps["off"], "fps_on": fps["on"], "fps_off_median": med_off,
        "fps_on_median": med_on, "fps_loss_pct": loss,
        "instrumentation_ms_p50": percentile(costs, 0.5), "instrumentation_ms_p95": p95,
        "pass_fps": loss <= 3.0, "pass_instrumentation": p95 < 0.5,
    }
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0 if result["pass_fps"] and result["pass_instrumentation"] else 1


if __name__ == "__main__":
    sys.exit(main())

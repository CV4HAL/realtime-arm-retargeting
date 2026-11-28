"""Session report (Corte A): the vision-loop rate of one recorded session.

    python src/analysis/report.py sessions/<id> [--json]

Writes summary.json into the session folder and prints a short table (or the JSON with
--json). numpy only. The full report (latency, accuracy, figures) is Corte B.
"""
import argparse
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from analysis import metrics  # noqa: E402

LABELS = {
    "camera": "Camera delivery (1/dt grab_end)",
    "processing": "Processing (1/(render_end - grab_end))",
    "loop": "Effective loop (1/dt grab_start)",
}


def build_summary(session_dir):
    session = metrics.load_session(session_dir)
    meta = session["meta"]
    return {
        "session": Path(session_dir).name,
        "source": meta.get("source"),
        "frames": len(session["frames"].get("frame_idx", [])),
        "vision_loop_hz": metrics.vision_loop_rate(session["frames"]),
    }


def format_table(summary):
    lines = [f"Session {summary['session']} ({summary['frames']} frames)",
             f"{'Vision loop, Hz':40} {'mean':>7} {'SD':>7} {'p5':>7} {'p50':>7} {'p95':>7}"]
    for key, label in LABELS.items():
        s = summary["vision_loop_hz"][key]
        if s.get("n", 0) == 0:
            lines.append(f"{label:40} {'no data':>7}")
            continue
        lines.append(f"{label:40} {s['mean']:7.1f} {s['sd']:7.1f} {s['p5']:7.1f} {s['p50']:7.1f} "
                     f"{s['p95']:7.1f}")
    overall = summary["vision_loop_hz"].get("loop_overall_hz")
    if overall is not None:
        lines.append(f"Frames / duration: {overall:.1f} Hz (the mean of 1/dt weighs short "
                     "intervals more)")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Summarise one CV4HAL session (Corte A)")
    parser.add_argument("session", help="session folder, e.g. sessions/20261128-185923Z_demo")
    parser.add_argument("--json", action="store_true", help="print the JSON instead of the table")
    args = parser.parse_args(argv)
    session_dir = Path(args.session)
    if not (session_dir / "session.json").exists():
        parser.error(f"{session_dir} is not a session folder (no session.json)")
    summary = build_summary(session_dir)
    (session_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2) if args.json else format_table(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())

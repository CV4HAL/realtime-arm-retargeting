"""Corte A analysis: the vision-loop rate metric and the session report."""
import json

import numpy as np
import pytest

from analysis import metrics, report
from test_session_e2e import FRAMES, _run


def frames_from(starts_ms, grab_ms, proc_ms):
    start = np.asarray(starts_ms, dtype=float) * 1e6
    grab_end = start + np.asarray(grab_ms, dtype=float) * 1e6
    return {"frame_idx": np.arange(len(start), dtype=float), "t_grab_start_ns": start,
            "t_grab_end_ns": grab_end, "t_render_end_ns": grab_end + np.asarray(proc_ms) * 1e6}


def test_steady_loop_gives_exact_rates():
    n = 50
    rates = metrics.vision_loop_rate(frames_from(np.arange(n) * 40.0, [5.0] * n, [10.0] * n))
    for key, hz in (("camera", 25.0), ("processing", 100.0), ("loop", 25.0)):
        s = rates[key]
        assert s["mean"] == pytest.approx(hz) and s["sd"] == pytest.approx(0.0, abs=1e-9)
        assert s["p5"] == pytest.approx(hz) and s["p95"] == pytest.approx(hz)
    assert rates["camera"]["n"] == n - 1 and rates["processing"]["n"] == n
    assert rates["loop_overall_hz"] == pytest.approx(25.0)


def test_each_rate_uses_its_own_stamps():
    """Camera delivery follows grab_end, the loop follows grab_start, processing is per frame."""
    starts = [0.0, 30.0, 60.0, 90.0]
    grabs = [10.0, 5.0, 20.0, 5.0]          # grab_end at 10, 35, 80, 95 ms
    procs = [10.0, 20.0, 5.0, 4.0]
    rates = metrics.vision_loop_rate(frames_from(starts, grabs, procs))
    camera = 1000.0 / np.diff([10.0, 35.0, 80.0, 95.0])
    assert rates["camera"]["mean"] == pytest.approx(camera.mean())
    assert rates["camera"]["p50"] == pytest.approx(np.percentile(camera, 50))
    assert rates["processing"]["mean"] == pytest.approx(np.mean(1000.0 / np.asarray(procs)))
    assert rates["loop"]["mean"] == pytest.approx(1000.0 / 30.0)


def test_summary_has_mean_sd_and_percentiles():
    values = np.arange(1.0, 101.0)
    s = metrics.summarize(values)
    assert s["n"] == 100 and s["mean"] == pytest.approx(50.5)
    assert s["sd"] == pytest.approx(np.std(values, ddof=1))
    assert (s["p5"], s["p50"], s["p95"]) == pytest.approx(tuple(np.percentile(values, [5, 50, 95])))
    assert metrics.summarize([np.nan]) == {"n": 0}


def test_missing_and_non_positive_intervals_are_skipped():
    f = frames_from([0.0, 33.0, 33.0, 66.0], [1.0, 1.0, 1.0, 1.0], [5.0, 5.0, 0.0, 5.0])
    f["t_render_end_ns"][3] = np.nan  # a frame that never rendered
    rates = metrics.vision_loop_rate(f)
    assert rates["loop"]["n"] == 2 and rates["processing"]["n"] == 2
    assert all(np.isfinite(rates["loop"][k]) for k in ("mean", "p5", "p95"))


def test_empty_session_has_no_rates():
    assert metrics.vision_loop_rate({})["loop"] == {"n": 0}


def test_report_on_a_recorded_session(monkeypatch, tmp_path, capsys):
    _run(monkeypatch, ["--dry-run", "--record", "--sessions-dir", str(tmp_path)])
    (session,) = list(tmp_path.iterdir())
    assert report.main([str(session)]) == 0
    out = capsys.readouterr().out
    assert "Effective loop" in out and "p95" in out
    summary = json.loads((session / "summary.json").read_text(encoding="utf-8"))
    loop = summary["vision_loop_hz"]["loop"]
    assert summary["frames"] == FRAMES and loop["n"] == FRAMES - 1 and loop["mean"] > 0


def test_report_rejects_a_folder_that_is_not_a_session(tmp_path):
    with pytest.raises(SystemExit):
        report.main([str(tmp_path)])

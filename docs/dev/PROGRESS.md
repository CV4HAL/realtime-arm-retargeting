# CV4HAL-01 · progress ledger

Resume from this file and `git log`, not from memory. One row per gate; evidence is a command, a
number, or a file. `PENDIENTE-HUMANO` means the step needs something this run did not have (the
physical Lite 6 or a real operator clip) and says exactly how to run it.

Parameters: `CLIP_PATH` empty · `DASHBOARD=on` · `VIDEO=on` (Corte B) · `UI_DEFAULT=v1` ·
`CORTE=A`.

## Base

CV4HAL-01 requires CV4HAL-00 merged in `main`. On 2026-11-28 CV4HAL-00 was not merged yet (its PR
needs review: [PR #15](https://github.com/CV4HAL/realtime-arm-retargeting/pull/15)), so this branch is
built **on top of `fix/safety-shutdown-recovery`**. Its draft PR targets `main` (CI only runs on
PRs to `main`), so until PR #15 merges it also lists the CV4HAL-00 commits: review only what comes
after `c4562a0`. If PR #15 changes before it merges, rebase this branch onto it
(`git rebase --onto <new 00 head> c4562a0`).

The first build of this milestone (2026-11-23, on the old `main`, before the revised spec) is kept
on branch `wip/telemetry-corte-b` / tag `cv4hal-01-precut` (its gate tags are
`cv4hal-01-precut-gate-2` ... `-6`). It already contains Corte B work (the
full analysis, the v2 operator view, the dashboard) and its review (`docs/dev/REVIEW.md` there);
Corte B starts by porting those onto this branch.

## Gates (Corte A)

| Gate | Phase | Status | Tag | Evidence |
|---|---|---|---|---|
| G0 | Recon | PASS | `cv4hal-01-gate-0` | `docs/dev/RECON.md` answers (a)-(g) with file:line; byte layout; simulator zero-field table; backend = `raw_socket`. Characterization test committed first (`d83472f`) on the CV4HAL-00 base; red-check: `MAX_STEP_MM` 8 -> 8.5 fails the servo golden, 1 px text move fails the 3 window cases. |
| G1 | Characterization, source, clock, bus, writer | PASS · (iii) PENDIENTE-HUMANO | `cv4hal-01-gate-1` | (i) `tests/test_characterization.py`: identical robot commands, v1 window pixels and servo-link calls (including the CV4HAL-00 halt) with telemetry off and `--record`. (ii) `tests/test_telemetry_core.py`: bus drops and exact counts with 4 concurrent producers, `recent()` under concurrent appends, writer close/columns/flush errors/no close under a live thread, session json and consent, sources (file end, loop, realtime). (iii) needs an operator clip: `.venv\Scripts\python src\analysis\overhead.py --clip <clip.mp4> --runs 5` (pass: FPS loss <= 3 %, instrumentation p95 < 0.5 ms). (iv) `tests/test_session_e2e.py`: dry-run session over FakeCapture, all 5 CSV + session.json, monotonic stamps, no camera images, writer closes when `run()` raises. |
| G2 | Robot observer (read-only) | PASS | `cv4hal-01-gate-2` | `tests/test_robot_observer.py` (15): byte layout against hand-built packets incl. the manual's -pi errata, frame splitter resync and lookahead, truncated and reconnect counting, `sdk_callback` backend with `is_simulation`, and a read-only arm proxy that fails on any call outside `FakeArm.READ_ONLY`. Simulator (`.venv\Scripts\python tests\sim\gate2.py --seconds 60`): 30003 at 99.1 Hz, 30002 at 5.0 Hz, parsed pose vs `get_position()` 4.7e-7 mm / 2.4e-5 deg; 60 s recorded session: 6 files, 0 drops, 0 truncated, 0 reconnects, servo 1798 ticks at 29.97 Hz, 0 halts. An earlier run halted (SDK code 3, response timeout, sends up to 4.9 s behind) while a CPU-heavy fuzz probe ran on the host; gate2 now fails on any halt or servo rate < 27 Hz (red-check: that session fails). Send latency off / record / record+observer, 20 s each: 30.0 Hz in all, p50 5-8 ms, p95 17-25 ms. |
| G3 | Vision-loop FPS metric (Corte A subset of Phase 3) | PASS | `cv4hal-01-gate-3` | `src/analysis/metrics.py` `vision_loop_rate()`: camera delivery 1/dt(grab_end), processing 1/(render_end - grab_end), effective loop 1/dt(grab_start), each with mean, SD, p5, p50, p95, plus frames/duration. `src/analysis/report.py <session>` writes `summary.json` and prints the table (numpy only). `tests/test_analysis.py` (7): exact rates on a steady loop, each rate on its own stamps (red-check: camera on grab_start fails it), percentiles, skipped gaps, report on a recorded dry-run session. Gate 2 simulator session: loop p50 30.1 Hz, 30.0 Hz frames/duration; processing p50 174 Hz (fake tracker). Real figures need an operator clip or camera: PENDIENTE-HUMANO, run `.venv\Scripts\python src\analysis\report.py sessions\<id>` after a `--record` session. |
| G6 | Docs of what Corte A built | PASS | `cv4hal-01-gate-6` | `docs/TELEMETRY.md` (flags, session folder and every CSV, events incl. `halted`/`reenable`, clocks, observer backends, simulator limits, vision-loop rate, LeRobot mapping with the scene-camera note, guarantees); README and `docs/SIM_TO_REAL.md` command reference with PowerShell equivalents; `run.sh sim` whitelist (`--source --realtime --loop --record --consent --tag --operator --sessions-dir --observer`) and `run.sh analyze` (checked: help, missing folder, unknown flag, `bash -n`). Corte B items are named as not built. |
| G7 | Adversarial review, draft PR | PASS | `cv4hal-01-gate-7` | `docs/dev/REVIEW.md`: 0 critical, 2 high, 3 medium, 7 low, all high and medium fixed in `42b6bd8` with red-checked tests; deferred: L1 corrupt header drops the packet before it, L6 command equality with a live observer. After the fixes: 146 passed + 1 xfail, ruff clean; `tests/sim/gate2.py --seconds 60` pass (1800 servo ticks at 30.0 Hz, 0 halts, 0 drops, `session_stop` last, no false observer disconnects). Draft PR: `gh pr list --head feature/telemetry-ui`. |

## Where Corte B resumes

Start from this branch (after CV4HAL-00 is in `main`), not from `wip/telemetry-corte-b`. Port from
`wip/telemetry-corte-b` piece by piece, each with its own gate, and re-run the characterization
tests after each one.

1. **Video recorder** (`--record-video`, needs `--consent`; `validate_privacy` already enforces it)
   with its own bounded per-stream queue, never through the row bus, and its benchmark.
2. **Scene camera** (`observation.images.scene` in the LeRobot mapping, `docs/TELEMETRY.md`).
3. **Rest of Phase 3 analysis**: `servo_rate`, `stage_latencies`, `actuation_lag`, `end_to_end`,
   `tracking_error`, `gripper_response`, `depth_baseline` (`src/analysis/metrics.py` and
   `stats.py` there), the full `report.py` with figures and `requirements-analysis.txt`. Their
   old review findings M2, M5, L6, L8, L9 and M3 (trial) are in that branch's
   `docs/dev/REVIEW.md` and must be fixed while porting.
4. **Phase 4** operator view v2 (`--ui v2`; v1 stays the default) and **Phase 5** the read-only
   dashboard.
5. **Open items from this cut**: review L1 (a corrupt header drops the good packet before it),
   L6 (servo golden with a live `sdk_callback` / `raw_socket` observer), and Gate 1 (iii), the
   overhead benchmark on an operator clip (PENDIENTE-HUMANO).

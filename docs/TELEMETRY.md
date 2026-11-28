# Telemetry and session recording

The bridge can record when each stage of the pipeline ran, what was sent to the arm and what the
controller reported back. Telemetry **only observes**: it never changes the commands sent to the
arm (enforced by tests, see [Guarantees](#guarantees)).

Nothing is written unless you pass `--record`.

This page describes **Corte A** (before the Expo, 1 Dec 2026): recording, the robot observer and
the vision-loop rate. Video recording, the scene camera, the rest of the analysis, the operator
view v2 and the dashboard are **Corte B** and are not in this build (see
[`docs/dev/PROGRESS.md`](dev/PROGRESS.md)).

```powershell
# Windows (PowerShell): simulator, recording a session tagged "run3"
.venv\Scripts\python src\sim_bridge.py --record --tag run3 --operator op-02

# Replay a video instead of the camera (no robot), at the file's FPS. Keep operator clips in
# clips/ (git-ignored, like *.mp4/*.avi/*.mov/*.mkv): they are person data, never commit them.
.venv\Scripts\python src\sim_bridge.py --dry-run --record --source clips\operator.mp4 --realtime

# Vision-loop rate of a session
.venv\Scripts\python src\analysis\report.py sessions\20261128-153000Z_run3
```

```bash
# Linux / macOS
./run.sh sim --record --tag run3 --operator op-02
./run.sh analyze sessions/20261128-153000Z_run3
```

## Flags

| Flag | Effect |
|---|---|
| `--record` | Write a session folder under `--sessions-dir` (default `sessions/` in the repository, git-ignored). |
| `--consent` | The operator gave written consent to be recorded. Stored in `session.json`. |
| `--tag NAME` | Appended to the folder name. |
| `--operator ID` | Pseudonymous operator id (never a real name). |
| `--sessions-dir DIR` | Where session folders go. |
| `--source N\|FILE` | Camera index or video file. `--camera N` still works. |
| `--realtime` | Video files only: play at the file's FPS. Without it frames come as fast as they can be read (benchmarks). |
| `--loop` | Video files only: restart at the end. Without it the end of the file ends the run. |
| `--observer raw_socket\|sdk_callback` | How controller reports are read (below). Default `raw_socket`. |

No camera image is ever written in Corte A. Video recording (`--record-video`, Corte B) will
refuse to start without `--consent`; the check is already in `telemetry.session.validate_privacy`.

## Session folder

`sessions/<YYYYMMDD-HHMMSSZ>_<tag>/`

| File | Rate | One row per |
|---|---|---|
| `session.json` | once (rewritten at close) | the session: git sha and dirty flag, library versions, platform, args, source, consent, operator, clock anchor, robot firmware and per-stream counters (`packets`, `truncated` packets, `bytes_skipped`, `resyncs`, `handler_errors`, `reconnects`), row and drop counts, `writer_error`, `close_errors` |
| `frames.csv` | camera rate | processed camera frame |
| `servo.csv` | 30 Hz | servo command sent to the controller (none while HALTED: nothing is sent) |
| `robot_fast.csv` | ~100 Hz | controller report from port 30003 |
| `robot_rich.csv` | ~5 Hz | controller report from port 30002 |
| `events.csv` | irregular | event |
| `summary.json` | once | written by `report.py` |

An empty cell means *not available*, never zero (NaN and infinity are written as empty too).

### Units and frames

- Length **mm**, angles **degrees** (the bridge uses `is_radian=False`), current **A**,
  temperature **°C**, voltage **V**.
- Robot quantities are in the **Lite 6 base frame**.
- `sh_w_*`, `el_w_*`, `wr_w_*` are MediaPipe **world** landmarks in **metres**, origin between the
  hips, from the unmirrored image. `wr_img_*` are normalised image coordinates.

### `frames.csv`

| Column | Meaning |
|---|---|
| `frame_idx` | 0-based frame counter |
| `t_grab_start_ns`, `t_grab_end_ns` | around `cap.read()` |
| `t_pose_end_ns` | after `holistic.process` and the colour conversions |
| `t_map_end_ns` | after mapping, filtering, pinch, axis lock and orientation |
| `t_goal_set_ns` | after `set_gripper`/`set_goal` (in dry run, the same instant as `t_map_end_ns`) |
| `t_render_end_ns` | after `cv2.imshow` |
| `tracking` | 1 if the right arm was visible and mapped |
| `vis_shoulder`, `vis_elbow`, `vis_wrist` | MediaPipe visibility of the right arm |
| `sh_w_*`, `el_w_*`, `wr_w_*`, `wr_img_*` | landmarks (see above) |
| `offset_*` | normalised arm offset in [-1, 1] |
| `target_raw_*`, `target_filt_*` | target before and after the EMA filter |
| `commanded_*` | goal handed to the servo loop (after the axis lock) |
| `gesture`, `axis_lock`, `gripper_cmd` | active pinch, locked axis name, gripper command |
| `lhand_*` | left-hand angles before the dead zone (dual hand) |
| `orient_offset_*`, `clutch` | orientation offset sent and clutch state (dual hand) |

### `servo.csv`

`tick_idx, t_scheduled_ns, t_send_start_ns, t_send_end_ns, goal_{x,y,z},
cmd_{x,y,z,roll,pitch,yaw}, ret_code, error_code, warn_code, status`

`cmd_*` is exactly what `set_servo_cartesian` received (after `limit_step`). `t_scheduled_ns` is
when the tick was due; the difference to `t_send_start_ns` is how late the tick went out. The
row of the command that made the link halt carries its `ret_code`/`error_code` and the HALTED
status.

### `robot_fast.csv`

`t_recv_ns, backend, motion_state, mode, cmd_cache, j1..j6, tcp_{x,y,z,roll,pitch,yaw}, tau1..tau6`

`cmd_cache` is the number of commands waiting in the controller cache. `tau*` is joint torque, or
current if the controller was set to report current.

### `robot_rich.csv`

`t_recv_ns, error_code, warn_code, temp_j1..j6, current_j1..j6, voltage_j1..j6, planned_tcp_speed,
cmd_counter, gpio_state, gpio_error, servo_error_j1..j6, is_simulation`

**The tool IO (gripper, suction) is not in any report stream.** Reading it would mean polling the
controller's command port, which shares a lock with `set_servo_cartesian`, or enabling another
port with a `set_*` call. Both break the observe-only rule (details in
[`docs/dev/RECON.md`](dev/RECON.md) (f)).

### `events.csv`

`t_ns, kind, detail_json`

| Kind | When |
|---|---|
| `session_start`, `session_stop` | first and last row; `session_stop` is written by the writer itself after everything else, carries the final drop counters and is never dropped |
| `gripper_cmd` | the bridge sent open/close: `closed`, `t_return_ns` (when the SDK call returned), `ret_code` |
| `halted` | the link halted after a robot error (CV4HAL-00): `halt_id`, `ret_code`, `error_code` (the same values the halt decision used) |
| `reenable` | the operator pressed E then Y: `ok: true` with `resync_xyz` (mm, where the command restarts from) and `resync_orientation_offset` (deg); or `ok: false` with `reason: "not ready"` (codes, `position_code`, `error_code`, `state`) or `reason: "abandoned"` (a shutdown started during the attempt) |
| `state_change` | `source: bridge` for the status shown in the overlay (`SERVO`, `HALTED ...`, `HALTED - re-enabling...`); `source: controller` for mode changes and motion-state changes other than the routine 1 ↔ 2 (moving/ready) toggling, which stays in `robot_fast.csv` |
| `error`, `warn` | controller error or warning code changed, with the decoded label (`C31 Collision Caused Abnormal Current`) |
| `tracking_lost`, `tracking_regained` | the right arm stopped or started being tracked |
| `drops` | records were dropped because the writer queue was full (counts per stream) |
| `observer` | `status: "started"` (the observer, once); per port `connected`, `disconnected` (with `reason`; not logged when the bridge itself stops the observer), `reconnected` (with the count), `handler_error` (a packet that could not be handled; first one and every 1000th) |

Events have their own queue, drained before the other rows, and `session_start`, `session_stop`,
`halted` and `reenable` are never dropped. Rows are in the order they were written, which can
differ slightly from time order: sort by `t_ns`.

## Clocks and uncertainty

- **One clock.** Every `*_ns` value is `time.perf_counter_ns()` on the host. `session.json` →
  `clock_anchor` pairs it with UTC once (`perf_ns`, `utc_ns`, and the skew of that pairing).
- **The controller's reports carry no timestamp of their own**: bytes 1-4 are the packet length.
  They are stamped when they arrive on the host, so they include network and TCP jitter.
- A packet is stamped by the `recv()` that completes it, and packets completed by the same
  `recv()` share a stamp. Rarely, when the next packet's header is cut short and its first bytes
  do not match the expected length, the packet waits for the next `recv()` (one report period
  late at most).
- **The 5 Hz stream limits the time resolution of anything only it reports** (errors, warnings,
  temperatures) to about 200 ms. Mode and motion state are also in the 100 Hz stream.
- `t_grab_end_ns - t_grab_start_ns` is only the `read()` call. Camera exposure and driver
  buffering happen before the host sees the frame.
- Stamps are taken in the Python threads that do the work, so they include GIL waits. That is what
  the pipeline actually experiences, not the cost of the stage in isolation.

## How controller reports are read

Default **`raw_socket`**: the observer opens its own read-only connections to ports **30003**
(100 Hz) and **30002** (5 Hz) and parses them (`src/telemetry/report_parser.py`). The bridge's
`XArmAPI` only opens 30002, and switching it to the 100 Hz stream would stop the SDK refreshing
`error_code`, which the servo loop reads every tick. That would change control, so the observer
keeps its own sockets.

`--observer sdk_callback` registers a callback on the bridge's `XArmAPI` instead: no extra
connection, but only 5 Hz. It exists to cross-check the parser.

Byte layout, the manual errata (`DB 0F 49 C0` is −π, not +π) and the evidence are in
[`docs/dev/RECON.md`](dev/RECON.md).

## In the simulator

The Docker simulator reports itself as a simulation robot (`is_simulation` in `robot_rich.csv`).
Then:

- **the SDK never sends gripper or suction commands to it** (they return 0 without doing anything);
- joint torques, temperatures, currents, voltages, `cmd_cache` and the command counter stay at zero;
- timing describes the simulator and this host, not the Lite 6.

`tests/sim/gate2.py` checks a 60 s recorded session against the simulator (report rates, parsed
pose against `get_position()`, the servo loop holding its rate with no halt). Run it on an
otherwise idle machine: a busy host slows the simulator's replies until the SDK times out (code
3) and the bridge halts, as designed.

## Vision-loop rate

`src/analysis/report.py <session> [--json]` writes `summary.json` into the session folder and
prints a table. numpy only, no extra requirements.

| Rate | Formula (per frame) | What it says |
|---|---|---|
| Camera delivery | `1 / Δ t_grab_end` | how fast frames arrive |
| Processing | `1 / (t_render_end − t_grab_end)` | the rate pose, mapping and drawing alone would allow |
| Effective loop | `1 / Δ t_grab_start` | the rate the loop really ran at |

Each is summarised with mean, SD, p5, p50 and p95. `Frames / duration` is also printed: the mean
of `1/Δt` weighs short intervals more, so it is above frames/duration whenever intervals vary.
When a file is replayed without `--realtime`, camera delivery is the file read speed.

## Mapping to LeRobot

Only a mapping; the export itself is a later milestone.

| LeRobot field | Source |
|---|---|
| `observation.state` | `robot_fast.csv` `j1..j6` (deg; convert to rad if the policy expects it), optionally `tcp_*` |
| `action` | `servo.csv` `cmd_{x,y,z,roll,pitch,yaw}` (Cartesian servo targets, mm/deg) |
| `observation.images.<camera>` | none in Corte A. Corte B adds a **scene camera** that films the arm and the workspace, which is what a policy needs; the operator camera films a person and is only recorded with `--record-video --consent`, so it is not meant for a dataset |
| `timestamp` | `*_ns` minus `clock_anchor.perf_ns`, in seconds; align streams by nearest timestamp |
| `episode_index` | one session folder = one episode |
| `frame_index` | `frames.csv` `frame_idx` |

The streams run at different rates (camera, 30 Hz, 100 Hz), so the export has to resample them to
one rate.

## Guarantees

- **Observe only.** `tests/test_characterization.py` pins the commands sent to the robot, the v1
  window pixels and the servo-link calls (including a CV4HAL-00 halt) on the code before
  telemetry existed, and checks them with telemetry off and with `--record`. In those tests the
  robot observer is not attached (the bridge test uses a fake link); the observer is tested on
  its own: `tests/test_robot_observer.py` runs it behind a proxy that fails on any call outside a
  read-only list, and scans `src/telemetry` and `src/analysis` for any `XArmAPI` command
  (`set_*`, `get_*`, ...). With the observer attached, `tests/sim/gate2.py` checks the servo rate
  and that the bridge never halts in the simulator, not the commands themselves.
- **Telemetry failures stay in telemetry.** A failing hook in the servo thread switches telemetry
  off for the link and is printed once; the servo loop and its commands do not change
  (`tests/test_telemetry_safety_events.py`). Closing a session never raises: a full disk or a
  locked `session.json` is recorded in `writer_error` / `close_errors`
  (`tests/test_telemetry_failures.py`).
- **Never blocks the control threads.** Producers only `put_nowait` onto a bounded queue; when it is
  full the record is dropped and counted (`drops` events and `session.json`).
- **Privacy.** Nothing is written without `--record`. Corte A writes no camera image at all.
  `sessions/`, `clips/` and video files are git-ignored. Never commit a session or a clip.

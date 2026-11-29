# Operator shell (`--ui v2`)

One window, laid out like a small desktop around the camera. It **only shows**: views, toggles
and clicks never send anything to the arm. v1 stays the default until after the Expo
(1 Dec 2026).

```powershell
# Windows (PowerShell), simulator
.venv\Scripts\python src\sim_bridge.py --ui v2
# also save the session
.venv\Scripts\python src\sim_bridge.py --ui v2 --record --tag run3 --operator op-02
# no robot, tracking only
.venv\Scripts\python src\sim_bridge.py --ui v2 --dry-run
```

```bash
# Linux / macOS
./run.sh sim --ui v2
./run.sh sim --ui v2 --record --tag run3 --operator op-02
```

![OPERATE](img/shell_operate.png)

## Views

| Key | View | What it shows |
|---|---|---|
| `1` | OPERATE | Camera (mirrored, with the v1 arm and hand drawing), SYSTEM, TRACKING, WORKSPACE (top X-Y and side X-Z, commanded and reported, 2 s trail), TIMING (p50 / p95 per stage over 5 s), GRIPPER, ORIENTATION, and the last log lines |
| `2` | TELEMETRY | Joints J1-J6 over 5 s, reported TCP against the last command sent, the distance between them, controller state |
| `3` | ANALYTICS | Vision loop rate histogram, where the frame time goes, servo interval, session counters |
| `4` | LOG | Events (`events.csv`) and console lines (the `[safety]` messages) merged in time order |
| `5` | CONNECTIONS | Robot, servo command rate, report streams 30003 / 30002, camera, recording and writer, plus the safety notes |

`Tab` cycles the views; clicking a tab does the same.

| | | |
|---|---|---|
| ![HALTED](img/shell_operate_halted.png) | ![TELEMETRY](img/shell_telemetry.png) | ![ANALYTICS](img/shell_analytics.png) |
| ![LOG](img/shell_log.png) | ![CONNECTIONS](img/shell_connections.png) | ![LOST](img/shell_operate_lost.png) |

## Keys

| Key | Effect |
|---|---|
| `1`-`5`, `Tab` | switch view (or click a tab) |
| `S` | arm and hand overlay on the video, on / off |
| `W` | 2 s trail in the workspace plots, on / off |
| `F` | full screen |
| `H` | help card |
| `E`, then `Y` | re-enable the arm after HALTED (Y within 3 s). Unchanged from v1 |
| `Q` / `Esc` | quit; the gripper / suction is turned off. Unchanged from v1 |

The shell never takes `E`, `Y`, `Q` or `Esc`, and a mouse click never re-enables anything. The
dock chips for S, W, H and F are clickable too.

## Look

- **Colour means state** (ISA-101, high-performance HMI): normal operation is drawn in neutrals;
  **amber** is a warning (tracking lost or a landmark below 0.5 visibility, an orientation near its limit, an axis
  lock, the loop waiting); **red** is an
  alarm (HALTED, controller error, servo thread stopped). A test checks that nothing is red in
  normal operation.
- **The frame follows the FrED Factory look** (Tecnologico de Monterrey x MIT): light grey desk,
  white panels, Tec blue for the chrome (top bar, active view, panel titles), dark navy text. The
  blue never signals a state. No logos are drawn: if official artwork may be used, it can go in
  the top bar later.
- No text or transparency over the video except what v1 already draws there; the HALTED banner
  sits on top of the video panel.

## How it works

- `src/ui/shell.py` composes one 1600x900 canvas per frame from: the mirrored camera frame,
  this frame's values from `run()`, the telemetry bus (its ring buffers and state), the console
  lines (`src/ui/console.py`) and a few `RobotLink` attributes it only reads. Render p95 is about
  2-6 ms on the lab laptop (`tests/test_operator_shell.py` checks < 15 ms).
- With `--ui v2` a telemetry bus always exists, so the robot observer runs (read-only, see
  [`TELEMETRY.md`](TELEMETRY.md)), but **nothing is written without `--record`**.
- v2 reads keys with `cv2.pollKey()`, which does not sleep. `cv2.waitKey(1)` costs about 15 ms per
  frame on Windows (one timer tick); in a recorded v1 session the loop ran at ~21 Hz for that
  reason. v1 is unchanged.
- Snapshots: `.venv\Scripts\python scripts\render_ui_snapshots.py` re-renders `docs/img/shell_*.png`
  from synthetic state (`src/ui/demo.py`), with no camera or robot.

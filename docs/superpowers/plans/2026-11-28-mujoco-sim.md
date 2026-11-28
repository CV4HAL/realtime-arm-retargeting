# MuJoCo Lite 6 simulation — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** a physics Lite 6 that the existing bridge teleoperates with `--sim mujoco`, plus a headless pick-and-place environment, an oracle policy and episode recording for a future learning agent.

**Architecture:** `SimArm` implements the `XArmAPI` surface the bridge uses, on top of a MuJoCo model built from the vendored Menagerie Lite 6 (calibrated to the controller's link lengths). `RobotLink` gets an `arm_factory` so the same safety layer, telemetry and operator shell drive it. `Lite6PickEnv` steps the same `SimArm` in manual mode for agents.

**Tech Stack:** Python 3.11, mujoco 4.0.1 (optional), numpy, OpenCV (existing).

**Spec:** `docs/superpowers/specs/2026-11-28-mujoco-sim-design.md`

## Global Constraints

- Branch `explore/mujoco-sim`. Never real hardware; `SimArm` opens no socket.
- `mujoco==4.0.1` only via `requirements-sim.txt`; every new test module starts with `mujoco = pytest.importorskip("mujoco")`; nothing outside `src/simulation/` imports mujoco at module level.
- Vendored files in `sim/assets/ufactory_lite6/` are never edited (Menagerie commit `79a68d43c43bf2a2b281495be4c0fe7759506db2`).
- Units at the `SimArm` boundary: mm and degrees (`is_radian=False`), SDK return conventions (`0` / `(code, value)`); MuJoCo internally metres / radians.
- Calibrated link offsets: link1 z 0.2433, link3 x 0.2000, link4 (x, y) (0.087, -0.2276), link6 y 0.0615 (metres).
- Workspace box unchanged: centre (250, 0, 200) mm, half sizes (100, 150, 100) mm; `MAX_STEP_MM` 8.
- Collision threshold 60 N (C31, state 4); recovery when robot contact force < 20 % of it for 0.2 s; joint limit error 23.
- v1 and `--ip` runs unchanged: `tests/test_characterization.py` stays green; default install (no mujoco) passes the full suite.
- Commits: no `Co-Authored-By` trailer. Everything on drive D (`TMP`/`TEMP` on `D:\tmp` for pip).
- Recordings under `sessions/sim/` (git-ignored); operator camera frames never stored.

## Review Focus

1. `--sim mujoco` without mujoco installed → exits with one line naming `requirements-sim.txt`, no traceback (Task 5).
2. No OpenGL context for offscreen rendering (remote desktop, headless CI) → the SIM view says "render unavailable", the bridge keeps running (Task 6).
3. An operator goal the arm cannot reach (IK does not converge) → the arm stops at the closest reachable pose, no NaN, no fault (Task 2, Task 3).
4. `R` pressed while servoing normally → ignored with a console line, the arm never jumps (Task 6).
5. Physics blows up (non-finite qpos) → `SimArm` reports a controller error and the bridge halts instead of sending NaN poses (Task 4).

## Note on the design

The design proposed a new `--observer sim` backend. The existing `sdk_callback` backend already reads `register_report_callback` reports from the arm object, so `SimArm` delivers SDK-shaped reports and `--sim` defaults the observer to `sdk_callback`. Same outcome, no new backend.

## File Structure

```
src/simulation/__init__.py     SIM_ASSETS path, is_available()
src/simulation/model.py        build_model(tool, scene) -> SimModel (MjModel + ids)
src/simulation/ik.py           solve_ik(...)
src/simulation/sim_arm.py      SimArm (XArmAPI surface, manual + real-time stepping, faults, tool IO, reports)
src/simulation/render.py       SceneRenderer (offscreen scene camera -> BGR)
src/simulation/env.py          Lite6PickEnv
src/simulation/oracle.py       OraclePolicy
src/simulation/recorder.py     EpisodeRecorder, load_episode
sim/scenes/pick_place.xml      platform, part, bin, scene camera (no arm)
scripts/sim_oracle_demos.py    oracle over N seeds, success report, optional recording
src/sim_bridge.py              arm_factory in RobotLink, --sim flags, SIM view wiring
src/ui/shell.py                6th view SIM, R / X keys
tests/test_sim_model.py, test_sim_ik.py, test_sim_arm.py, test_sim_faults.py,
tests/test_sim_bridge.py, test_sim_view.py, test_sim_env.py, test_sim_oracle.py, test_sim_recorder.py
docs/SIMULATION.md, README.md, run.sh
```

---

### Task 1: Calibrated model, tools and scene

**Files:** Create `src/simulation/__init__.py`, `src/simulation/model.py`, `sim/scenes/pick_place.xml`; Test `tests/test_sim_model.py`

**Interfaces:**
- Produces: `build_model(tool: str = "suction", scene: bool = True, calibrate: bool = True) -> SimModel`; `SimModel` dataclass with `model`, `arm_joint_ids` (6), `arm_qpos_adr` (6), `flange_site`, `tcp_site`, `tool` (`"suction" | "gripper" | "none"`), `tcp_offset_mm` (61.1 suction, 81.1 gripper, 0 none), `part_body`, `part_joint`, `bin_body`, `scene_camera`, `tool_actuator` (or -1), `robot_geom_ids` (frozenset of robot + tool collision geoms), `home_qpos_deg = (0, 0, 90, 0, 90, 0)`.
- `simulation.is_available() -> bool` (mujoco importable); `simulation.SIM_ASSETS` = repo `sim/assets/ufactory_lite6`.

- [ ] **Step 1: failing tests** in `tests/test_sim_model.py`:
  - `test_calibrated_fk_matches_the_controller`: for every pose in `tests/fixtures/lite6_fk_ufactory.json`, the flange site position matches `flange_mm_deg[:3]` within 0.1 mm and orientation within 0.01 deg (rpy in fixture is SDK roll-pitch-yaw, ZYX, degrees), with `build_model(tool="none", scene=False)`.
  - `test_uncalibrated_model_is_off_by_about_a_millimetre`: `calibrate=False` worst error between 0.5 and 2 mm (guards the fixture and the calibration).
  - `test_tcp_offsets`: with `home_qpos_deg`, `tcp_site` is `tcp_offset_mm` from `flange_site` along the flange z axis for `suction` and `gripper`.
  - `test_gripper_closes_with_positive_force`: gripper tool, actuator +10 N for 0.5 s → left finger qpos > -0.5 mm; -10 N → < -7 mm.
  - `test_scene_part_is_reachable_inside_the_box`: part rest position (after 1 s settle) plus `tcp_offset` above its top face lies inside the workspace box, for both tools; bin centre likewise.
- [ ] **Step 2:** run `.venv\Scripts\python -m pytest tests/test_sim_model.py -v` → FAIL (module missing).
- [ ] **Step 3: implement `build_model`** with `mujoco.MjSpec.from_file` on `lite6.xml` (`none`, `suction`) or `lite6_gripper_wide.xml` (`gripper`); set the calibrated body `pos` values from Global Constraints; for `suction` add body `vacuum_cup` under `link6` with the vendored `vacuum_gripper_lite` visual + collision meshes, a cup geom (cylinder r 8 mm, h 4 mm) at z 0.0611 carrying an `adhesion` actuator (`gain` such that it holds a 50 g part against gravity at 3x margin), and site `tcp` at z 0.0611; for `gripper` alias `end_effector` as the tcp site; for `scene=True` attach `pick_place.xml` (platform top at z 0.090 m under the box, part 30 mm cube 50 g friction 1.0 with a free joint, bin 120x120 mm with 40 mm walls at (0.25, 0.12, 0.09), camera `scene` looking at (0.25, 0, 0.15)).
- [ ] **Step 4:** tests pass.
- [ ] **Step 5:** commit `feat(sim): calibrated Lite 6 model with suction / gripper tools and pick-place scene`.

### Task 2: Inverse kinematics

**Files:** Create `src/simulation/ik.py`; Test `tests/test_sim_ik.py`

**Interfaces:**
- Consumes: `SimModel` (Task 1).
- Produces: `solve_ik(sm: SimModel, data, target_pos_mm, target_rpy_deg, q0_rad, max_iter=50, tol_mm=0.05, damping=1e-3) -> IKResult(q_rad: np.ndarray[6], pos_err_mm: float, rot_err_deg: float, converged: bool)`. Does not modify `data.qpos` of the caller (works on a scratch `MjData`).

- [ ] **Step 1: failing tests:**
  - `test_reaches_random_targets_in_the_box`: 50 seeded targets uniform in the workspace box, tool pointing down (rpy 180, 0, 0), from home: `converged` and `pos_err_mm < 0.5`, `rot_err_deg < 0.1`.
  - `test_unreachable_target_returns_the_closest_pose`: target (900, 0, 200) mm → `converged is False`, all `q_rad` finite, within joint ranges, and the reached point is closer to the target than home.
  - `test_ik_does_not_touch_the_callers_data`.
- [ ] **Step 2:** FAIL. **Step 3:** damped least squares on `mj_jacSite` for `tcp_site` (6x6 position + rotation error), clamp to joint ranges each iteration. **Step 4:** PASS. **Step 5:** commit `feat(sim): damped least-squares IK`.

### Task 3: `SimArm` — the XArmAPI surface

**Files:** Create `src/simulation/sim_arm.py`; Test `tests/test_sim_arm.py`

**Interfaces:**
- Consumes: `build_model`, `solve_ik`.
- Produces: `SimArm(tool="suction", seed=0, realtime=False, physics_hz=500, report_hz=30)` with attributes `connected`, `error_code`, `warn_code`, `state`, `mode`, `version = "mujoco-4.0.1 lite6"`, `is_simulation_robot = True`, `default_is_radian = False`, and methods with SDK signatures: `clean_error()`, `clean_warn()`, `motion_enable(enable=True)`, `set_mode(mode)`, `set_state(state)`, `move_gohome(speed=None, wait=False)`, `get_position(is_radian=None) -> (0, [x,y,z,r,p,y])`, `set_position(x, y, z, roll, pitch, yaw, speed=None, wait=False, **kw)`, `set_servo_cartesian(mvpose, is_radian=False, **kw)`, `get_err_warn_code(show=False)`, `open_lite6_gripper(sync=True)`, `close_lite6_gripper(sync=True)`, `stop_lite6_gripper(sync=True)`, `get_tgpio_output_digital() -> (code, [o0, o1, 0, 0, 0])`, `register_report_callback(cb, **kw)`, `release_report_callback(cb)`, `emergency_stop()`, `disconnect()`. Extra (sim only): `step(n=1)`, `reset(seed=None)`, `lock` (threading.RLock), `sm` (SimModel), `data`, `part_pose() -> (pos_mm, quat)`, `robot_contact_force() -> float`, `sim_time_s`.
- Tool IO mapping (matches the Lite 6 SDK): close → outputs `[1, 0]`; open → `[0, 1]`; stop → `[0, 0]`.
- Reports: dict `{"cartesian": [mm, deg], "joints": [deg x 7], "state", "cmdnum": 0, "error_code", "warn_code"}` at `report_hz` of simulated time.

- [ ] **Step 1: failing tests** (manual mode, `realtime=False`, advance with `arm.step(n)`):
  - `test_bridge_surface_exists`: every name in the design's surface list exists; return shapes match `FakeArm` for the same calls.
  - `test_servo_cartesian_follows_a_target`: after `prepare`-like calls and `move_gohome(wait=True)`, a target 20 mm away reached within 0.5 mm after 1 s simulated; `get_position` units mm / deg.
  - `test_unreachable_servo_target_stays_finite` (Review Focus 3).
  - `test_commands_are_ignored_when_stopped`: `set_state(4)` → `set_servo_cartesian` returns non-zero, pose unchanged.
  - `test_suction_picks_and_drops_the_part`: move the cup onto the part, close → lift 50 mm → part lifted ≥ 45 mm; stop → part falls.
  - `test_tool_outputs_follow_the_sdk_mapping`.
  - `test_reports_reach_the_observer`: `RobotObserver(bus, "sim", "sdk_callback", arm=arm).start()`, step 1 s → `robot_fast` ring has ≥ 25 records with finite joints.
  - `test_simarm_opens_no_socket`: monkeypatch `socket.socket` to raise; full test above still passes.
- [ ] **Step 2:** FAIL. **Step 3:** implement; `move_gohome` / `set_position(wait=True)` in manual mode step internally until within 0.5 mm or 10 s simulated (timeout → code 1); joint speed limited to 180 deg/s in servo following. **Step 4:** PASS. **Step 5:** commit `feat(sim): SimArm with the XArmAPI surface the bridge uses`.

### Task 4: Faults: collision stop, recovery, limits, blow-up

**Files:** Modify `src/simulation/sim_arm.py`; Test `tests/test_sim_faults.py`

**Interfaces:** Produces `SimArm.collision_threshold_n = 60.0`, `fault_hold_qpos` (set at the fault), error codes 31 / 23 / 1 (non-finite physics).

- [ ] **Step 1: failing tests:**
  - `test_pushing_into_the_platform_raises_c31_and_holds_the_measured_pose`: servo the TCP 60 mm below the platform top → `error_code == 31`, `state == 4`, and 0.5 s later robot contact force < 12 N (the arm stopped pushing).
  - `test_clean_error_fails_while_the_contact_persists_then_succeeds`: after a C31, monkeypatch `arm.robot_contact_force` to return 50.0 → `clean_error()` leaves `error_code == 31`; switch it to 0.0, step 0.1 s → still 31 after `clean_error()`; step another 0.15 s → `clean_error()` clears to 0.
  - `test_robotlink_halts_and_reenables_with_e_then_y_on_simarm`: `RobotLink` with `arm=SimArm` (manual stepping driven from the tests' `SimClock` ticks via `arm.step(16)` per tick), collision → HALTED; `keys(link, {30: E, 33: Y})` → re-enabled, first command within 8 mm of `get_position()`.
  - `test_joint_limit_raises_23`.
  - `test_non_finite_physics_raises_an_error_not_nan_poses` (Review Focus 5): inject NaN into `data.qvel` → `error_code != 0`, `get_position` returns the last finite pose.
- [ ] **Step 2–5:** FAIL, implement, PASS, commit `feat(sim): collision stop, recovery and limit faults`.

### Task 5: Bridge integration (`--sim mujoco`)

**Files:** Modify `src/sim_bridge.py`; Test `tests/test_sim_bridge.py`

**Interfaces:**
- Produces: `RobotLink(..., arm_factory=None)` — `connect()` uses `arm_factory()` when given, else `XArmAPI(self.ip)`; nothing else in `RobotLink` changes. CLI: `--sim {mujoco}`, `--sim-tool {suction,gripper}` (default suction), `--sim-seed N` (default 0). With `--sim`: observer default `sdk_callback`; `SimArm(realtime=True)`; `--dry-run` or a non-default `--ip` together with `--sim` → `parser.error`.
- Real-time mode in `SimArm`: a daemon thread stepping physics paced to wall time under `lock`; `disconnect()` stops it.

- [ ] **Step 1: failing tests:**
  - `test_sim_flag_uses_simarm_and_no_xarm`: patch `xarm.wrapper.XArmAPI` to fail; run `run()` with `--sim mujoco` over `fakes.FakeCapture` + `FakeHolistic` for 60 frames → no failure, `SimArm` received servo commands, shutdown turned the tool off (`get_tgpio_output_digital` all zero).
  - `test_sim_rejects_dry_run_and_ip`.
  - `test_sim_without_mujoco_says_how_to_install` (Review Focus 1): make `simulation.is_available` return False → `SystemExit` with message containing `requirements-sim.txt`.
  - `test_v1_paths_unchanged`: existing `tests/test_characterization.py` and `tests/test_safety.py` pass (run them in this step's verification).
  - `test_importing_the_bridge_does_not_import_mujoco`: in a subprocess, `import sim_bridge; assert "mujoco" not in sys.modules`.
  - `test_shutdown_drops_a_held_part`: with the part held by suction, `RobotLink.shutdown()` → adhesion off, part z falls ≥ 20 mm within 1 s.
- [ ] **Step 2–5:** FAIL, implement, PASS, commit `feat(sim): --sim mujoco drives SimArm through the unchanged safety layer`.

### Task 6: Scene rendering and the SIM view

**Files:** Create `src/simulation/render.py`; Modify `src/ui/shell.py`, `src/sim_bridge.py`; Test `tests/test_sim_view.py`

**Interfaces:**
- Produces: `SceneRenderer(arm: SimArm, width=640, height=480, hz=15)` with `frame() -> np.ndarray | None` (cached BGR, re-rendered at most `hz` times per second; `None` plus `self.error` set when no GL context). `SimHandle(arm: SimArm, renderer: SceneRenderer)` in `render.py` with `reset()` (→ `arm.reset()`), `emergency_stop()` (→ `arm.emergency_stop()`), `status() -> dict(contact_n, tool_on, part_in_bin, sim_time_s)`. `OperatorShell(..., sim: SimHandle | None = None)`; the top bar shows `SIM MUJOCO` when `sim` is given; when present `VIEWS` gains `"SIM"` (key `6`). Keys in the SIM view: `r` → `sim.reset()` only when the robot is HALTED or not in SERVO, else console line `[sim] R ignored while servoing`; `x` → `sim.emergency_stop()`. Neither is in `RESERVED_KEYS`.
- [ ] **Step 1: failing tests:** `test_top_bar_says_sim_mujoco`; `test_sim_view_renders_scene_and_status` (synthetic `sim` with a renderer returning a fixed image → canvas contains it; panels show contact force, tool state, part-in-bin); `test_render_unavailable_is_shown_not_raised` (Review Focus 2: renderer `frame()` returns None with `error`) ; `test_r_is_ignored_while_servoing` (Review Focus 4) and accepted while HALTED; `test_x_triggers_emergency_stop`; `test_sim_keys_never_reach_the_robot` (consumed keys reported as None to `request_reenable`); `test_red_means_alarm_and_nothing_else` still passes with the SIM view in normal state.
- [ ] **Step 2–5:** FAIL, implement (renderer: `mujoco.Renderer`, camera `scene`, RGB→BGR; catch exceptions at construction and render), PASS, commit `feat(sim): scene camera and SIM view in the operator shell`.

### Task 7: Agent environment

**Files:** Create `src/simulation/env.py`; Test `tests/test_sim_env.py`

**Interfaces:**
- Produces: `Lite6PickEnv(seed=0, tool="suction", image_size=(96, 96) | None, control_hz=30, max_seconds=20.0)`; `reset(seed=None) -> obs`; `step(action) -> (obs, reward, terminated, truncated, info)`. `action = np.array([dx_mm, dy_mm, dz_mm, tool])`, deltas clipped to ±8 mm (`MAX_STEP_MM`), target clamped to the workspace box, orientation fixed (180, 0, 0), `tool > 0.5` = on. `obs = {"joints_deg": (6,), "tcp": (6,), "tool": (), "part_pos_mm": (3,), "part_quat": (4,), "image": (H, W, 3) uint8 when image_size}`. Reward 1.0 on success (part centre inside the bin footprint, below its rim, tool off), else 0; `info["success"]`, `info["fault"]`. Terminated on success or fault; truncated at `max_seconds`.
- [ ] **Step 1: failing tests:** `test_same_seed_same_actions_same_observations` (100 random actions, two envs, arrays equal); `test_different_seeds_move_the_part` (within the 60x60 mm patch); `test_actions_are_clipped_and_boxed`; `test_collision_terminates_with_failure`; `test_headless_runs_5x_faster_than_real_time` (`image_size=None`, 300 steps < 2 s wall, i.e. 10 s simulated).
- [ ] **Step 2–5:** FAIL, implement on `SimArm(realtime=False)` stepping `physics_hz / control_hz` substeps per action, PASS, commit `feat(sim): Lite6PickEnv`.

### Task 8: Oracle policy

**Files:** Create `src/simulation/oracle.py`, `scripts/sim_oracle_demos.py`; Test `tests/test_sim_oracle.py`

**Interfaces:** Produces `OraclePolicy(env)` with `act(obs) -> action`; phases `above_part, descend, grip, lift, above_bin, descend_bin, release, retreat`. Script: `sim_oracle_demos.py --tool suction|gripper --seeds 10 [--record DIR]` prints `success k/N` and exits 0 only if k ≥ 9 for N = 10.
- [ ] **Step 1: failing test** `test_oracle_solves_9_of_10_seeds[suction|gripper]`. **Step 2–5:** FAIL, implement, PASS, commit `feat(sim): oracle policy for pick-place`.

### Task 9: Episode recording (oracle and human)

**Files:** Create `src/simulation/recorder.py`; Modify `scripts/sim_oracle_demos.py`, `src/sim_bridge.py`; Test `tests/test_sim_recorder.py`

**Interfaces:**
- Produces: `EpisodeRecorder(root: Path, meta: dict)` with `add(t_s, joints_deg, tcp, command_pose, tool_cmd, part_pos_mm, part_quat, image=None)`, `close(success: bool) -> Path` writing `episode_<UTC>_<seed>.npz` with arrays `t, joints, tcp, command, tool, part_pos, part_quat, images (N,H,W,3) uint8 or absent`, and `meta` JSON string (`seed, tool, source ("oracle"|"human"), orientation_varies, success, control_hz, version`). `load_episode(path) -> dict`; `delta_actions(ep) -> np.ndarray (N-1, 4)` from consecutive `command` + `tool`.
- Bridge: with `--sim` and `--record`, a human episode starts at connect / `R`, ends on success (detected each frame), `R`, or quit; files under `<sessions-dir>/sim/`; `orientation_varies = args.dual_hand`. Only scene-camera images are stored.
- [ ] **Step 1: failing tests:** `test_round_trip` (write 50 steps with images, load, arrays equal, meta parsed); `test_delta_actions_match_env_action_space` (oracle episode recorded via the script: replaying `delta_actions` in a fresh env with the same seed reproduces success); `test_human_episode_boundaries` (bridge run over FakeCapture with `--sim --record`: one file per `R` press, `source == "human"`, no operator frames in the npz). 
- [ ] **Step 2–5:** FAIL, implement, PASS, commit `feat(sim): episode recording for oracle and human demonstrations`.

### Task 10: Docs, run.sh, end-to-end check

**Files:** Create `docs/SIMULATION.md`; Modify `README.md`, `run.sh`, `docs/OPERATOR_UI.md`

- [ ] **Step 1:** `docs/SIMULATION.md`: install (`pip install -r requirements-sim.txt`, temp on D), run (`.venv\Scripts\python src\sim_bridge.py --sim mujoco --ui v2 [--sim-tool gripper] [--record]`), keys (6 SIM, R, X), the environment API with a 10-line example, the oracle script, the episode format, calibration evidence (0.0027 mm), what the sim does not model. README one line; `run.sh sim` whitelist `--sim --sim-tool --sim-seed`.
- [ ] **Step 2:** full suite with mujoco: `.venv\Scripts\python -m pytest -q` → all pass; ruff clean.
- [ ] **Step 3:** live run with the camera: `--sim mujoco --ui v2 --record` for 60 s, then `report.py` on the session: loop ≥ 20 Hz, servo ≥ 29 Hz, 0 drops; pick the part by hand once.
- [ ] **Step 4:** commit `docs(sim): simulation guide`, push `explore/mujoco-sim`.

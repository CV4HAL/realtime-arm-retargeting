# MuJoCo physics simulation of the Lite 6 (exploration branch)

Branch: `explore/mujoco-sim` (off `feature/operator-shell`). Status: design, 2026-11-28.

## Intent

An exploration branch, owned by the project lead, to see what the project can become. The main
paper will centre on a **learning agent**, so the simulation is valued as a bridge to that: a
place where a person demonstrates tasks by teleoperating with the existing camera pipeline, and
where an agent can later practise the same task on its own, faster than real time.

It is not part of the Expo demo (1 Dec 2026) and must not change it.

## Goals

1. **Teleoperate a physics Lite 6** with the existing bridge: `--sim mujoco` instead of `--ip`.
   Same tracking, mapping, safety layer (HALTED, E then Y, tool off at exit), telemetry and
   operator shell (`--ui v2`).
2. **Physical consequences.** A hard collision raises a controller-like error (C31) so HALTED and
   E then Y are exercised with real contacts. Objects can be pushed, gripped and sucked.
3. **One task scene** to start: pick a part from a table and place it in a bin. Success is
   detectable.
4. **An agent-facing environment**: reset / step / observation / reward, headless and
   deterministic, faster than real time, on the same simulated arm the bridge drives.
5. **A scripted "oracle" policy** that solves the task, to prove the environment loop works and
   to generate synthetic demonstrations.
6. **Episode recording** (human or oracle): observations, actions, success, scene-camera images,
   in a simple format that a LeRobot exporter can convert later.
7. **See it**: the simulated scene rendered from a scene camera, shown in the operator shell.

## Non-goals

- Training a learning agent (that is the paper's work, elsewhere).
- Reproducing the UFACTORY controller exactly. The UFACTORY Docker simulator remains the
  reference for controller behaviour (codes, timing, limits); MuJoCo is the reference for physics.
- Real hardware. Never. The physics sim is selected explicitly and never talks to a network.
- A LeRobot exporter (format chosen so one is easy; writing it is later).
- Tuning contact physics to match the real cell.

## Anti-goals (failure even if it "works")

- Any change in behaviour of the v1 demo path or of `--ip` runs. The characterization tests must
  stay green and nothing in the default install may require `mujoco`.
- A second, divergent safety layer: the sim must go through the same `RobotLink` code.
- Hidden network or hardware access from the sim path.

## Constraints

- Windows first, Python 3.11, everything on drive D (venv, assets, temp, caches).
- `mujoco` 4.0.1 is an **optional** dependency (`requirements-sim.txt`); tests that need it are
  skipped when it is missing (CI keeps the default install).
- Model: MuJoCo Menagerie `ufactory_lite6`, pinned to commit
  `79a68d43c43bf2a2b281495be4c0fe7759506db2`, vendored in `sim/assets/ufactory_lite6/` with its
  BSD-3 licence (UFACTORY) and a `MENAGERIE_COMMIT` file. Vendored files are never edited.
- No new dependency beyond `mujoco` (and what it pulls: glfw, PyOpenGL).

## Facts established during recon

- Menagerie's Lite 6 orientation matches the controller's forward kinematics to 0.0007 deg over
  25 poses. Position differs by 0.6-1.4 mm because the URDF link lengths are slightly longer than
  the controller's nominal ones: base height 243.5 vs 243.3 mm, upper arm 200.2 vs 200.0 mm,
  flange 62.5 vs 61.5 mm (and forearm 227.61 vs 227.6). Measured with
  `arm.get_forward_kinematics` on the UFACTORY simulator, no motion. Setting those four offsets to
  the nominal values with `MjSpec` brings the worst error to 0.0027 mm (checked; the 25 poses are
  captured in a fixture).
- Gripper variants: two slide fingers, 8.1 mm stroke each, force motor +/-10 N. **Positive force
  closes, negative opens** (checked). The narrow variant opens to ~16 mm only; the wide variant
  opens from ~22 to ~38 mm. `end_effector` site 81.1 mm past the flange.
- A vacuum gripper mesh is vendored (`assets/{visual,collision}/vacuum_gripper_lite.stl`, 78 mm
  across, 61 mm long) but no MJCF uses it.
- The bridge uses this `XArmAPI` surface: `connected`, `error_code`, `warn_code`, `state`,
  `clean_error`, `clean_warn`, `motion_enable`, `set_mode`, `set_state`, `move_gohome`,
  `get_position`, `set_position`, `set_servo_cartesian`, `get_err_warn_code`,
  `open_lite6_gripper`, `close_lite6_gripper`, `stop_lite6_gripper`, `get_tgpio_output_digital`,
  `disconnect`; the observer's `sdk_callback` backend uses `register_report_callback` /
  `release_report_callback`.
- The UFACTORY simulator's SDK cannot move joints directly (`set_servo_angle` fails on its empty
  serial number); forward kinematics queries work.

## Approaches considered

| | Approach | Trade-off |
|---|---|---|
| **A (chosen)** | **MuJoCo as a stand-in controller.** A `SimArm` implements the `XArmAPI` surface above on top of MuJoCo. The bridge runs unchanged with `--sim mujoco`; an agent environment drives the same `SimArm`. | One arm for human demos and agents; the real safety layer sees physical collisions; deterministic and faster than real time for agents. Needs inverse kinematics and an approximation of controller semantics. |
| B | Mirror twin: the UFACTORY simulator stays in control, MuJoCo copies its joints and adds objects. | Controller fidelity, but needs Docker, runs only in real time (useless for training), and a kinematically copied arm pushes objects unrealistically. |
| C | A standalone agent environment, no bridge. | Clean for agents, but duplicates teleoperation and safety; human demos would not come from the real pipeline. |

Chosen by the project lead: **A**.

## Design

### Layout

```
sim/
  assets/ufactory_lite6/        vendored Menagerie model (untouched) + LICENSE + MENAGERIE_COMMIT
  scenes/pick_place.xml         table, part, bin, scene camera; includes the arm built in code
src/simulation/
  model.py                      build the MjModel: load Menagerie MJCF with MjSpec, apply the
                                kinematic calibration, attach the tool (gripper or suction), add the scene
  sim_arm.py                    SimArm: the XArmAPI surface over MuJoCo (+ IK, faults, tool IO)
  ik.py                         damped least-squares IK on the flange / TCP site
  env.py                        Lite6PickEnv: reset / step / obs / reward / success, headless
  oracle.py                     scripted policy for the pick-place task
  recorder.py                   episode files (npz) + scene-camera frames
  render.py                     offscreen scene camera -> BGR image
scripts/
  sim_oracle_demos.py           run the oracle for N seeds, report success, write episodes
requirements-sim.txt            mujoco==4.0.1
```

### Model (`model.py`)

- Load `lite6.xml` (or `lite6_gripper_narrow.xml`) with `mujoco.MjSpec`, change the four link
  offsets to the controller's nominal values (243.3 / 200.0 / 227.6 / 61.5 mm), compile.
  **Acceptance:** MuJoCo forward kinematics matches `get_forward_kinematics` of the UFACTORY
  simulator to < 0.1 mm and < 0.01 deg on 25 recorded poses. The poses and the expected flange
  poses are captured once into a test fixture so the test runs without Docker.
- Units: MuJoCo is in metres and radians; `SimArm` speaks the SDK's mm and degrees
  (`is_radian=False`, as the bridge uses it).
- Tools, chosen with `--sim-tool gripper|suction` (default `suction`, what the cell uses):
  - `gripper`: the Menagerie **wide** gripper, which fits the 30 mm part (the narrow one opens to
    16 mm). `close_lite6_gripper` = +10 N, `open_lite6_gripper` = -10 N,
    `stop_lite6_gripper` = 0 N.
  - `suction`: the vendored `vacuum_gripper_lite` mesh on the flange, with a small cup geom at
    its tip carrying a MuJoCo `adhesion` actuator. "Close" turns adhesion on, "open" / "stop"
    turns it off.
- **TCP = tool tip**, per tool, as when the end effector is set in UFACTORY Studio on the real
  cell: the gripper's `end_effector` site (81.1 mm past the flange) or the cup tip (61.1 mm).
  `get_position`, `set_position`, `set_servo_cartesian` and IK all use it. The calibration test
  uses the flange (tool offset 0), like the controller's forward kinematics.
  - Tool IO read-back (`get_tgpio_output_digital`) reports the two outputs exactly as the bridge
    expects for the real tool, so the shutdown read-back path is exercised.
- Scene (`pick_place.xml`): floor; a **raised work platform** inside the bridge's workspace box
  (box centre 250, 0, 200 mm, half sizes 100 / 150 / 100 mm, so TCP z from 100 to 300 mm),
  high enough that both tools reach the part and the bin with the TCP inside the box (with the
  tool tip as TCP, a part at base height could never be reached). One part (30 mm cube, light,
  high friction), one open bin on the platform, and a fixed scene camera. Part spawn pose
  randomised by seed within a 60 x 60 mm patch.

### `SimArm` (`sim_arm.py`)

A class with the `XArmAPI` surface listed above, same signatures, same return conventions
(code 0 on success, `(code, value)` tuples). Internals:

- **Physics thread** in real-time mode (bridge use): steps MuJoCo at 500 Hz (dt 2 ms) under a
  lock, paced to wall time. In **manual mode** (agents) there is no thread; `env.step()` advances
  the physics a fixed number of substeps.
- **Commands.**
  - `set_servo_cartesian(pose_mm_deg)`: sets the TCP target. Each physics step runs IK from the
    current joints toward the target and sends joint position targets to the position actuators.
    Joint speed is limited, which approximates the controller's servo following.
  - `set_position(..., wait=True)` and `move_gohome(wait=True)`: the same, moving at the given
    speed, and returning once arrived (within 0.5 mm, or a timeout gives a non-zero code).
  - `get_position()`: the TCP pose from the current joints, in mm and deg, roll-pitch-yaw like
    the SDK.
- **States and modes**, mirroring what the safety layer relies on:
  - States: 0 or 1 ready / moving, 3 paused, 4 stopped. `set_state(4)` stops, freezing the targets.
  - `motion_enable(False)` releases the actuators (gravity, slow fall); `motion_enable(True)` holds again.
  - `set_mode` is recorded. In stopped or error states, servo commands are ignored and return non-zero.
- **Faults.**
  - Contact force between a robot link or tool and anything except the held part above a
    threshold (default 60 N, tunable) sets `error_code = 31` and `state = 4`, like a collision
    stop.
  - On that stop the actuators **hold the joint pose measured at the moment of the fault**, not
    the last target. The arm stops pushing, so the contact force relaxes, as on the real arm.
  - **"The contact is gone"** means robot contact force below 20 % of the threshold for 0.2 s.
    `clean_error` succeeds only then; before that the error comes back. If the arm stays pinned,
    `R` (reset the scene) is the fallback. Both paths are tested.
  - A joint at its limit sets error code 23 (joint angle exceeds limit).
  - `emergency_stop()` exists for tests and for a key in the shell (see below).
- **Reports.**
  - `register_report_callback` delivers the SDK-shaped report dict at 100 Hz from the physics thread.
  - A new observer backend `--observer sim` reads `SimArm` state directly into the telemetry bus
    (fast and rich records), so the shell's TELEMETRY / CONNECTIONS views work unchanged.
  - `is_simulation` is reported True.
- **No network.** `SimArm` never opens a socket. The bridge refuses `--sim` together with a
  non-default `--ip`.

### Bridge integration

- `RobotLink` gains an optional `arm_factory` (default: `XArmAPI`); `connect()` calls it instead
  of `XArmAPI(self.ip)`. That is the only change in `RobotLink`.
- `--sim mujoco [--sim-tool suction|gripper] [--sim-seed N]` in `parse_args`. With `--sim`, the
  top bar shows `SIM MUJOCO` and the observer backend defaults to `sim`.
- **Shell:** a sixth view `6 SIM` shows the scene camera (rendered at ~15 Hz offscreen, cached
  between frames) beside the operator camera, plus contact force, tool state and task success.
  Keys in that view: `R` resets the scene (only while HALTED or not servoing, so the arm never
  jumps), `X` triggers `emergency_stop()` to practise the HALTED path. Neither key is E, Y, Q or
  Esc.

### Agent environment (`env.py`)

- `Lite6PickEnv(seed, tool="suction", image_size=(96, 96), control_hz=30)`, with a plain Python
  API (`reset() -> obs`, `step(action) -> obs, reward, terminated, truncated, info`). It follows
  Gymnasium's conventions without depending on it.
- **Action:** a TCP delta (dx, dy, dz in mm, clipped to the bridge's 8 mm per step) plus a tool
  on/off command. Orientation is fixed, tool pointing down, as in single-hand teleoperation.
  It goes through the same `limit_step` and workspace box as the bridge.
- **Observation:** joint angles, TCP pose, tool state, part pose, and optionally the scene-camera
  image.
- **Reward:** sparse success (part inside the bin, tool off) plus an optional shaped term. Episodes
  truncate at 20 s of simulated time. A collision fault terminates the episode with failure.
- **Determinism:** same seed and actions give the same observations (tested).
- **Speed:** headless stepping must run at least 5x faster than real time on the lab laptop
  without images.

### Oracle and recording

- `oracle.py`: a state machine on the true part pose: above the part, descend, tool on, lift,
  above the bin, descend, tool off, retreat. **Acceptance:** at least 9 of 10 seeds succeed with
  each tool.
- `recorder.py`: one `.npz` per episode under `sessions/sim/` (git-ignored): time, joints, TCP,
  **commanded absolute TCP pose (6) and tool command** (the agent environment's delta actions are
  derived from consecutive commands, so human and oracle episodes convert to the same action
  space), part pose, success, seed, tool type, and the scene-camera frames as a uint8 array.
  - Human teleop episodes go through the same recorder when `--sim` and `--record` are both
    given. **One human episode** runs from the start (or an `R` reset) to success, `R`, or quit.
    Success ends the episode but does not move the scene: it resets only on `R`.
  - `--dual-hand` is allowed in the sim. Its episodes store the orientation as well and are
    flagged `orientation_varies`, because the environment keeps the orientation fixed.
  - The shell's REC indicator applies. Operator camera frames are never stored (privacy rule
    unchanged).

### Tests (skipped without `mujoco`)

- Calibrated FK against the captured fixture `tests/fixtures/lite6_fk_ufactory.json` (25 poses
  from the UFACTORY simulator's `get_forward_kinematics`, captured 2026-11-28; < 0.1 mm,
  < 0.01 deg).
- IK reaches 50 random targets in the workspace box to < 0.5 mm.
- `SimArm` contract: every method the bridge calls exists with the same return shapes. The
  existing `RobotLink` safety tests are run with `SimArm` instead of `FakeArm` where they apply.
- A collision gives `error_code 31`, then HALTED in `RobotLink`. E then Y re-enables only once
  the contact is gone, and the first command after re-enable is within 8 mm of the real pose.
- Shutdown with suction on turns adhesion off, and the part drops.
- Environment determinism, the speed budget, oracle success, and the recorder round-trip.
- Characterization tests unchanged and green; the default install (no `mujoco`) still imports
  and runs everything else.

## Left to the builder

Physics parameters (contact solref / solimp, friction, part mass), the exact force threshold,
IK damping, render resolution, scene colours (follow `src/ui/theme.py`), file names inside the
layout above, how the npz is laid out internally.

## Decisions made after the builder check (the builder's calls, for the lead to check)

1. Gripper tool = Menagerie **wide** variant (the narrow one cannot hold the 30 mm part); force
   sign corrected (positive closes).
2. Collision stop holds the measured pose; recovery needs the force to drop below 20 % of the
   threshold for 0.2 s; `R` is the fallback.
3. The FK fixture is the 25 poses captured on 2026-11-28.
4. TCP is the tool tip per tool; the work platform is raised so the task lies inside the
   bridge's workspace box.
5. Episodes store absolute commands; delta actions are derived; a human episode spans start or
   `R` to success, `R` or quit; dual-hand episodes are flagged.
6. Suction uses the vendored `vacuum_gripper_lite` mesh.

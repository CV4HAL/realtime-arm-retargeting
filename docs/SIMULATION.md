# Physics simulation of the Lite 6 (MuJoCo)

Exploration branch `explore/mujoco-sim`. A MuJoCo Lite 6 that the bridge teleoperates with your
camera, plus a pick-and-place environment where a learning agent can practise the same task
faster than real time. It is optional and never needed for the demo.

![SIM view](img/shell_sim.png)

## Install (once)

Everything stays on drive D: the venv is the repo's, pip keeps no cache and its temporary files
go to `D:\tmp`.

```powershell
New-Item -ItemType Directory -Force D:\tmp\pip | Out-Null
$env:TMP = 'D:\tmp\pip'; $env:TEMP = 'D:\tmp\pip'
.venv\Scripts\python -m pip install --no-cache-dir -r requirements-sim.txt
```

`requirements-sim.txt` adds `mujoco==4.0.1` (it pulls glfw and PyOpenGL). Without it,
`--sim` says how to install it and everything else runs as before.

## Teleoperate the simulated arm

```powershell
.venv\Scripts\python src\sim_bridge.py --sim mujoco --ui v2
.venv\Scripts\python src\sim_bridge.py --sim mujoco --ui v2 --sim-tool gripper --sim-seed 3
.venv\Scripts\python src\sim_bridge.py --sim mujoco --ui v2 --record     # save your episodes
```

```bash
./run.sh sim --sim mujoco --ui v2
```

The bridge, the safety layer and the operator shell are the same as with the real arm:
- A hard collision (over 60 N) raises **C31**: the arm backs off 5 mm and stops, and the shell
  shows HALTED. **E then Y** re-enables only once the contact has stayed below 12 N for 0.2 s.
- Self-collision raises **C22**, a joint at its limit **C23**, and unstable physics **C29**.
- **Q** turns the tool off, so a part held by suction drops.

`--sim` refuses `--dry-run` and `--ip`: it never talks to a network.

| Key (view `6 SIM`) | Effect |
|---|---|
| `6` | the SIM view: scene camera, contact force, tool, part in bin, simulated time |
| `R` | reset the scene (only when HALTED or stopped, never under a servoing arm) |
| `X` | emergency stop, to practise HALTED and E then Y |

**Tools.**
- `suction` (default) is the vendored UFACTORY vacuum gripper mesh with MuJoCo adhesion. The
  index pinch turns it on.
- `gripper` is the Menagerie wide gripper; it opens 22-38 mm, which fits the 30 mm part.

## For a learning agent

```python
from simulation.env import Lite6PickEnv
from simulation.oracle import OraclePolicy, run_episode

env = Lite6PickEnv(seed=0, tool="suction", image_size=(96, 96))   # image_size=None: no camera
obs = env.reset(seed=0)            # joints_deg, tcp, tool, part_pos_mm, part_quat, image
obs, reward, terminated, truncated, info = env.step([4.0, 0.0, -4.0, 1.0])   # dx dy dz mm, tool
print(run_episode(env, OraclePolicy(env), seed=1))                  # {'success': True, ...}
```

**Interface.**
- **Action:** a TCP step, clipped to the bridge's 8 mm and kept in its workspace box. The tool
  is tool-down, on above 0.5.
- **Reward:** 1 when the part rests in the bin with the tool off.
- **Episode end:** a controller fault ends it as a failure; it is truncated after 20 s.

**Measured on the lab laptop.**
- Deterministic: same seed and actions give the same observations.
- More than 5x faster than real time without images.
- The oracle solves 10 of 10 seeds with each tool.

**Oracle demonstrations.**
```powershell
.venv\Scripts\python scripts\sim_oracle_demos.py --tool suction --seeds 10 --record sessions\sim\oracle
```

## Episode files

One `.npz` per episode (oracle runs under the folder you choose, human runs under
`sessions\sim\`, which is git-ignored).
- **Row layout:** row `t` is the observation before action `t` plus the absolute command it
  produced.
- **Arrays:** `t, joints, tcp, command, tool, part_pos, part_quat`, and `images` (96x96 scene
  camera).
- **Metadata:** `meta` is JSON with seed, tool, source (`oracle` / `human`),
  `orientation_varies` (dual-hand), success and `start_command`.
- **Back to agent actions:** `simulation.recorder.delta_actions(ep)` gives the agent's actions,
  so human and oracle episodes convert to the same dataset. Replaying an oracle episode's
  actions reproduces its success (tested).
- **Privacy:** only the scene camera is stored, never the operator camera.

**Human episodes.**
- An episode runs from connect (or `R`) to success, `R`, or quit.
- One row per servo command the simulated arm accepted (30 Hz), each with the state just before
  it, so the steps are the agent's (at most 8 mm).
- Nothing is recorded while HALTED, so a reset never shows up as a jump.
- When the scene renderer works, recording waits for its first frame, so every row has an image.

## How close it is to the real arm

- **Kinematics:** the vendored Menagerie model (BSD-3, UFACTORY; pinned in
  `sim/assets/ufactory_lite6/MENAGERIE_COMMIT`) is calibrated on load to the controller's link
  lengths. MuJoCo's forward kinematics matches the UFACTORY controller to **0.003 mm and
  0.0007 deg** on 25 poses (`tests/fixtures/lite6_fk_ufactory.json`). Without the calibration it
  is off by up to 1.4 mm.
- **Control:** position servos with gravity compensation (like the controller), joint speed
  limited to 180 deg/s, the TCP at the tool tip (61.1 mm suction, 81.1 mm gripper), as when the
  end effector is set in Studio.
- **Not modelled:**
  - the controller's own trajectory planner, its timing and the exact behaviour of its codes
    (the UFACTORY Docker simulator stays the reference for those);
  - contact parameters tuned to the real cell;
  - the real suction cup's dimensions (the vendored mesh is used as is).

## Known limitations

- Rendering needs OpenGL. Without it the SIM view says "render unavailable" and the rest keeps
  running.
- In one process, do not create an image environment (`Lite6PickEnv(image_size=...)`) after the
  bridge's SIM view has run: a second OpenGL context on another thread can crash. The bridge and
  the agent scripts are separate processes, so this only matters in tests.

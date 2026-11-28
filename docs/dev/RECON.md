# CV4HAL-01 · Phase 0 recon

Read-only survey before any telemetry code. Sources: xArm-Python-SDK 1.18.4 as installed in
`.venv` (paths below are relative to `site-packages/xarm/`), the UFACTORY **Lite 6 Developer Manual
V1.11.0** and **xArm Developer Manual V1.10.0** (local PDFs, not committed: manufacturer material),
and 10 s captures from the Docker simulator (`danielwang123321/uf-ubuntu-docker`, firmware
**v2.4.0**, `is_simulation = 1`). Date: 2026-11-23.

## Baseline

- Recon done on `main` at `1a6d1b1` (2026-11-23). On 2026-11-28 the branch was rebuilt on top of
  `fix/safety-shutdown-recovery` (CV4HAL-00); the SDK, manual and simulator facts below are unchanged.
- Python 3.11 venv, `pip install -r requirements.txt`: `pytest` 12 passed, `ruff check .` clean.

## SDK answers

### (a) `report_type`, ports, rates

- `XArmAPI(port, is_radian=False, do_not_open=False, **kwargs)` (`wrapper/xarm_api.py:15`) →
  `Base.__init__`. Defaults: `enable_report=True`, `report_type='rich'` (`x3/base.py:68-69`).
- `_connect_report` (`x3/base.py:1195-1220`): `'real'` → 30003, `'normal'` → 30001, anything else
  → 30002 (constants `core/config/x_config.py:258-267`). There is no `'dev'` value; any unknown
  string opens 30002 but parses it with the *normal* handler (`x3/base.py:1972-1984`).
- **A default `XArmAPI` opens only 30002.** It never opens 30003 or 30000.
- The SDK does not encode rates. Measured in the simulator (below): 30003 at 99.2 Hz, 30001 and
  30002 at 5.00 Hz, matching the manual (100 Hz / 5 Hz / 5 Hz).

### (b) What each report fills, with units

- Internally angles, the pose orientation and joint speeds are **radians**; xyz in mm. The
  properties convert with `default_is_radian` (`position` `x3/base.py:600-604`, `angles` `:639-642`).
- `__handle_report_real` (`x3/base.py:1577-1618`) fills state/mode, `cmd_num`, `angles`, `position`,
  `joints_torque` and the force-torque fields. **It never sets `error_code` or `warn_code`.**
- `__handle_report_normal` (`x3/base.py:1620-1812`) adds brake/enable bytes, `error_code`,
  `warn_code`, TCP offset, `tcp_load`, sensitivities and gravity.
- `__handle_report_rich` (`x3/base.py:1814-1970`) adds `temperatures` (int8 °C), `realtime_tcp_speed`
  and `realtime_joint_speeds` (planned values, per the manual and `report.py:335-336`), the counter,
  `voltages` (u16 / 100 → V), `currents` (fp32, A per the manual) and `cgpio_states`.
- `joints_torque` carries torque or current depending on `set_report_tau_or_i`
  (`wrapper/xarm_api.py:3203`). We only read it.
- While `0 < error_code <= 17` the SDK freezes `position` and `angles` (`x3/base.py:1602-1605`).

### (c) Callbacks

- `register_report_callback(callback, ...)` (`wrapper/xarm_api.py:2222`) delivers
  `{cartesian, joints, error_code, warn_code, state, mtable, mtbrake, cmdnum}` on **every parsed
  frame** (`x3/base.py:1284-1307`). Other `register_*_changed_callback` fire only on change.
- With the default `max_callback_thread_count=0` the callback runs **inline on the SDK report
  thread** (`x3/base.py:1103-1113`). A slow callback does not block the socket, but the receive queue
  keeps about 2 frames and drops the oldest (`core/comm/base.py:237-239`): the cost is stale data.

### (d) A second read-only socket

- Nothing in the SDK limits report clients, and the SDK never writes to a report socket
  (`x3/base.py:1204-1219`, `core/comm/base.py:138-251`).
- **Verified empirically:** with an `XArmAPI` connected to the simulator, our own sockets to 30003
  and 30002 received 99.0 Hz and 5.0 Hz, the SDK stayed connected, and the parsed pose matched
  `get_position()`. On the real controller this is still `PENDIENTE-HUMANO` (protocol P1).

### (e) Gripper `sync`

- `open_lite6_gripper(sync)` = `set_tgpio_digital(0, 1, sync)` + `set_tgpio_digital(1, 0, sync)`;
  close is `(0,0)/(1,1)` (`x3/gripper.py:909-925`). No `wait` parameter.
- `set_tgpio_digital` (`x3/gpio.py:133-149`) is decorated with `xarm_wait_until_not_pause`,
  `xarm_wait_until_cmdnum_lt_max` (blocks while `cmd_num >= 512`), `xarm_is_ready` and
  **`xarm_is_not_simulation_mode`**. It sends `sync` as one extra byte **only on firmware ≥ 2.4.101**
  (`core/wrapper/uxbus_cmd.py:758-785`). Docstring: sync=True "execute in the motion queue",
  False "execute immediately".
- Each call blocks the caller under the 502 command lock until the controller replies (2 s timeout).
  In the bridge that caller is the vision thread.
- **Two consequences:**
  1. `xarm_is_not_simulation_mode` returns 0 without sending anything when the controller reports
     itself as a simulation robot and `check_simulation_mode` is left at its default `True` (`x3/decorator.py:85-94`, `x3/base.py:75`, `x3/base.py:572-573`). The Docker
     simulator does (`is_simulation = 1`). **The gripper is never actuated in the simulator.**
  2. The simulator firmware is v2.4.0 < 2.4.101, so even outside that decorator `sync` would be
     dropped there. The Lite 6 on 28 Oct runs v2.5.100, where `sync=False` is honoured.

### (f) End-effector IO and suction

- Tool IO is **not** in 30001/30002/30003. It is read by polling port 502 (`get_tgpio_digital`,
  `x3/gpio.py:80-93`; `get_suction_cup` → `get_vacuum_gripper`, `x3/gpio.py:391-398`), or from the
  30000 stream after `set_tgpio_monitor_params` (`wrapper/xarm_api.py:4693-4708`), which is a write.
- The Lite 6 vacuum gripper has an air-pressure feedback line (manual §4.1, "Low or Normal").
- **Decision:** the observer does not read tool IO. Polling 502 contends the lock that
  `set_servo_cartesian` uses, and enabling 30000 is a `set_*` call; both break R1. The "real" gripper
  state in the operator view is therefore labelled *not observed*, and P3 measures the delay
  externally (see `docs/MEASUREMENT_PROTOCOLS.md`). `robot_rich.csv` has no `end_io_*` columns.

### (g) When the report drops

- After more than 3 consecutive 1 s timeouts the receive thread marks the link dead; the report
  thread reconnects every 2 s (`x3/base.py:1331-1350`). Values are **not reset**: `error_code`,
  `state` and the pose keep their last value, and no error callback fires.
- `connected` reflects only the 502 socket (`x3/base.py:549-550`).
- Our observer stamps every packet, so a gap shows up as a hole in `robot_fast.csv` and as an
  `observer … disconnected` event; it never invents a value.

## Report layout (0-based slices; manual §2.1.6 is 1-based)

Byte order: the length, the counters and the voltages are big-endian integers; every float is
little-endian fp32 (`core/utils/bytes_data.py`). No packet carries a timestamp.

| Slice | Type | Field | Streams |
|---|---|---|---|
| `[0:4]` | u32 BE | packet length | all |
| `[4]` | u8 | low nibble motion state, high nibble mode | all |
| `[5:7]` | u16 BE | commands in the controller cache | all |
| `[7:35]` | 7×fp32 | joint angles, rad | all |
| `[35:59]` | 6×fp32 | TCP x, y, z mm; roll, pitch, yaw rad | all |
| `[59:87]` | 7×fp32 | joint torque (or current) | all |
| `[87:135]` | 12×fp32 | external / raw force-torque (30003 only when length ≥ 135) | 30003 |
| `[87]` `[88]` | u8 | brake bits, enable bits | 30001/2 |
| `[89]` `[90]` | u8 | error code, warning code | 30001/2 |
| `[91:115]` | 6×fp32 | TCP offset | 30001/2 |
| `[115:131]` | 4×fp32 | TCP load (kg, x, y, z mm) | 30001/2 |
| `[131]` `[132]` | u8 | collision / teach sensitivity | 30001/2 |
| `[133:145]` | 3×fp32 | gravity direction | 30001/2 |
| `[145]` `[146]` | u8 | arm type, axis count | 30002 |
| `[151:181]` | 30 bytes | firmware version string | 30002 |
| `[229:245]` | 16×u8 | servo (error type, code) per joint | 30002 |
| `[245:252]` | 7×int8 | joint temperature °C | 30002 |
| `[252:256]` | fp32 | planned TCP speed mm/s | 30002 |
| `[256:284]` | 7×fp32 | planned joint speed rad/s | 30002 |
| `[284:288]` | u32 BE | command counter | 30002 |
| `[314]` | u8 | is simulation robot | 30002 |
| `[341:355]` | 7×u16 BE | joint voltage ×100 | 30002 |
| `[355:383]` | 7×fp32 | joint current A | 30002 |
| `[383]` `[384]` | u8 | control-box GPIO state, GPIO error | 30002 |

**Manual errata:** the worked example lists `DB 0F 49 C0 → 3.1415927`. As little-endian fp32 it
is **−3.1415927410125732** (`0xC0490FDB`). `18 00 4F 43 → 207.0003662109375` is correct. The tests
use the computed values.

## Simulator capture (10 s per port)

| Port | Packets | Size | Rate |
|---|---|---|---|
| 30003 | 993 | 135 B | 99.18 Hz |
| 30001 | 51 | 145 B | 5.00 Hz |
| 30002 | 51 | 574 B | 5.00 Hz |

Zero dropped or truncated packets. Idle pose `(87.0, 0.0, 154.2) mm, (180, 0, 0)°` (Lite 6 zero).

**Fields that are zero for the whole idle capture in the simulator** (do not read them as data):
joint angles, joint torques, `cmd_cache`, error and warning codes, TCP offset, servo codes,
temperatures, planned TCP and joint speeds, command counter, voltages, currents, GPIO state and
error. Constant non-zero: brake/enable bits (255), TCP load (0.82 kg, z 48 mm), sensitivities (3),
gravity `(0, 0, −1)`, `is_simulation = 1`, firmware `v2.4.0`. Which of the zero fields move when the
simulated arm moves is recorded at Gate 2 (`docs/dev/PROGRESS.md`).

## Error tables (manual chapter 3) → `src/telemetry/codes.py`

- Lite 6 manual §3.1 joint servo codes S0, S10-S12, S14-S23, S26-S28, S33-S36, S39, S40, S49, S52.
- §3.2.1 control box C1-C3, C11-C17, C19, C21-C27, C29-C39, C111. §3.2.2 warnings 11-14.
- G codes (gripper) come from the xArm manual (G9 … G36); the Lite 6 manual has none because its
  tools are digital IO.
- Titles copied from the SDK's English table (`core/config/x_code.py`), which matches the manual
  rows, so decoding works offline.

## Backend decision

**`raw_socket` is the default.** The 100 Hz stream needs 30003. A default `XArmAPI` does not open it,
and switching the bridge's `XArmAPI` to `report_type='real'` would stop the SDK refreshing
`error_code`, which `servo_loop` reads every tick: that changes control and breaks R1. So the observer
opens its own read-only sockets to 30003 and 30002 and parses them with `report_parser`.

`sdk_callback` is also implemented (`--observer sdk_callback`): it registers on the existing
`XArmAPI` and gives 5 Hz data with no extra connection, used to cross-validate the parser.

# CV4HAL-01 Corte A: adversarial review

## Review setup

- **Reviewer:** a subagent with no build context. It had the diff `c4562a0..3776ae5`, the rules (observe only, never block, privacy, failure isolation, `halted`/`reenable` events, no new dependencies, accurate docs) and read-only access. It could also use the simulator at 127.0.0.1.
- **Date:** 2026-11-28.
- **Fixes:** commit `42b6bd8`. The fix for each finding was red-checked: the new test fails with the fix reverted.

## Result

**0 critical, 2 high, 3 medium, 7 low.** The reviewer found no case where telemetry changes what is sent to the arm, blocks a control thread or delays the robot shutdown.

| Id | Finding | Outcome |
|---|---|---|
| H1 | A full disk or a locked file during `Telemetry.close()` raised out of `run()`. The other CSVs were left open and `session.json` was not finalised. | **Fixed.** Every close step is guarded and recorded in `writer_error` / `close_errors`. Each file close is guarded. `write_meta` retries, then falls back to a direct write. `run()` catches a failing close. Tests: `test_telemetry_failures.py`. |
| H2 | `docs/TELEMETRY.md` events table did not match the code: no `reconnected` event, a false `disconnected` on every exit, `session_stop` not always last, no event for an abandoned re-enable, `resync_pose` being xyz only, and the claim about stamps. | **Fixed in code and docs.** The observer logs `connected` / `reconnected` events. Our own stop no longer logs a disconnect. The writer writes `session_stop` last. An abandoned re-enable is logged as `reason: "abandoned"`. The event carries `resync_xyz` and `resync_orientation_offset`. A packet is emitted by the `recv()` that completes it when the next header's first bytes match. The stamp text says when one can still wait. |
| M1 | The `reenable` event had no test. | **Fixed.** `test_telemetry_safety_events.py` covers ok, not ready, abandoned and the `HALTED - re-enabling...` state change. Red-check: deleting the emit fails the test. |
| M2 | The documented clip paths (`clips/`) and video files were not git-ignored. | **Fixed.** `.gitignore` adds `clips/`, `*.mp4`, `*.avi`, `*.mov` and `*.mkv`, and the docs say so. |
| M3 | Safety events shared one bounded queue with the 100 Hz stream, so they were dropped first when the writer stalled. | **Fixed.** Events have their own queue, drained before rows. `session_start`, `session_stop`, `halted` and `reenable` go to an overflow list instead of being dropped. Red-check done. |
| L1 | The splitter could stall silently after a change of packet length. One corrupt header also dropped the good packet before it. | **Stall: fixed.** The length is learnt again after 2 KB without a packet; this is counted in `resyncs`. **Corrupt header: not fixed.** TCP makes corruption unlikely, and the packet is counted in `truncated`. Deferred. |
| L2 | `truncated` mixed bytes and packets. | **Fixed.** `truncated` counts packets. `bytes_skipped`, `resyncs` and `handler_errors` are separate counters. |
| L3 | Telemetry hooks had no exception isolation in the servo and reader threads. | **Fixed.** A failing hook turns telemetry off for the link, and the commands stay identical (test). A handler error is counted and logged, and the reader keeps going. |
| L4 | `error_code` was read up to four times per halting tick. | **Fixed.** It is read once per tick, and the halt, the reason and the logs all use that value. |
| L5 | A control byte and a stale commit id in the ledger, a reference to a Corte B document in RECON, and stale docstrings. | **Fixed.** |
| L6 | The tests proved less than the Guarantees section said: no command-equality check with the observer attached, and the scan allowed `get_*`. | **Scan: fixed.** It also forbids `get_*`; red-check: a planted `get_position()` fails it. **Guarantees text: fixed.** It now says exactly what is tested. **Command equality with a live observer: deferred** to Corte B. |
| L7 | NaN and inf were written as `nan` / `inf`; a failed camera open left an empty session folder. | **Fixed.** Both are now empty cells, and the session is created after the source opens. |

## After the fixes

- **Unit tests:** 146 passed, 1 strict xfail (inherited from CV4HAL-00). `ruff check .` is clean.
- **Simulator** (`tests/sim/gate2.py --seconds 60`):
  - Report rates: 30003 at 99.0 Hz, 30002 at 4.8 Hz.
  - Parsed pose: within 5.0e-7 mm of `get_position()`.
  - Servo loop: 1800 ticks at 30.0 Hz, with 0 halts and 0 drops.
  - `events.csv` ends with `session_stop`.
  - Observer events: `started` plus one `connected` per port, with no false disconnects.
  - All counters are 0.

## Still unverified (needs the real arm or an operator)

- How the real controller behaves with the two extra report connections. The documented fallback is `--observer sdk_callback`.
- The overhead gate (`src/analysis/overhead.py`), which needs an operator clip.
- How much GIL contention from the extra threads costs on the lab machine.
- Whether the controller ever sends NaN/inf, or changes report size within a connection.

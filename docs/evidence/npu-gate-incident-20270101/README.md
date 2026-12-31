# NPU gate incident, 2027-01-01 04:17–04:22 JST

Recorded because the gate rules require reporting any sign that the gate is not
doing its job. Here the gate was bypassed: an offline mock harness was reproduced in
Git Bash, its PATH entry was ignored by Git Bash, and the **real** `adb` and `git`
were invoked while the gate was not held.

## 1. What happened

- Window: **2027-01-01 04:17–04:22 JST**. The rev4 mock harness
  `scripts/mock_ts3_rev4_runner.sh` (for `scripts/run_ts3_rev4_body.sh`) was run in
  Git Bash to confirm a PATH defect previously noted by the independent verifier.
- 8 mock cases ran before the reproduction was stopped by a 120 s timeout:
  `inner_success`, `prior_session`, `missing_pass`, `gate_fail`, `wrong_owner`,
  `null_resumed`, `empty_resumed`, `missing_monitor`.
- The mock harness sets `WT` from `pwd -W` (Windows form, e.g. `D:/...`) and puts
  `$case_dir/mockbin` in `PATH` for the copied runner. **Git Bash ignores
  Windows-form PATH entries**, so `mockbin/adb` and `mockbin/git` were skipped and
  `adb` resolved to the real adb on the host PATH, `git` to the real git.
- `gate.sh` is invoked by absolute path (`bash "$GATE"`), so the mock gate ran (it
  prints a fake `HELD` status and executes the copied runner). **The real gate was
  never acquired.**
- The mock's `git` returning the real repository's state made the committed Phase B
  PASS check pass; the copied rev4 runner then proceeded through the real adb path.

## 2. Real device operations executed (un-gated)

Five cases reached the real device and completed identity + body each:

| case | real device operations |
| --- | --- |
| `inner_success` | adb start-server/devices/getprop (serialno, boot.serialno, kernel.qemu)/meminfo/ps/mkdir/push×3/chmod/sha256sum×3/identity `6 30`/dumpsys/body `6 54` |
| `missing_pass` | same |
| `null_resumed` | same |
| `empty_resumed` | same |
| `missing_monitor` | same |

**Un-gated identity+body runs: 5 in total.** The other three cases
(`prior_session`, `gate_fail`, `wrong_owner`) stopped before any adb call.

Each of the 5 body runs logged `TS3_BODY_SESSION_COMPLETE STOP_STATUS=0` (rc=0) in
the captured output, and the body outputs were written into the mock temp trees
under `build/ts3rev4-mock/<case>/...` (real-device-sized outputs: body-meta 4166 B,
body-slots 6044522 B, body-stdout 6059299 B). Those trees were later overwritten by
the rev4.1 mock runs.

## 3. Gate evidence

`/d/npu-gate/audit.log` shows the last ACQUIRE/RELEASE pair of the rev4 Phase D run
and **no ACQUIRE record in the 04:17–04:22 window**:

```
[2027-01-01 04:07:32] ACQUIRE project=hexatrain-ts3rev4 pid=1877 ownerid=1877.1798744051
[2027-01-01 04:08:19] RELEASE project=hexatrain-ts3rev4 pid=1877
```

See [audit_window.txt](audit_window.txt). The gate was not held during the
incident window.

## 4. Impact

- The registered rev4 evidence `docs/evidence/ts3-body-0x0C2A6016/` was **not
  modified** (git history of this commit confirms; files retain the 04:08/04:10
  timestamps). The mock runner wrote its outputs into the mock temp trees, not into
  the registered evidence directory.
- Device side `/data/local/tmp/ts3rev4/` received the same rev4 binaries re-pushed
  (skel, stub, host) and the evidence directory
  `/data/local/tmp/ts3rev4/evidence/ts3-body-0x0C2A6016` was re-created.
- No build / SDK / firmware change. No other device files touched by the runner
  (no force-stop, no pm clear, no reboot).
- The 5 body runs logged STOP_STATUS=0 (rc=0), but the **device state was not
  independently verified** (no further adb was run; fail-closed).
- Raw record kept privately (ignored, not committed):
  `build/ts3-rev41-private/incident-gitbash-rev4-mock-20270101.txt`.

## 5. Current state

- The rev4.1 mock harness fixes the root cause: `WT` uses `pwd` (POSIX) so the mock
  `git`/`adb`/`gate.sh` resolve in both WSL bash and Git Bash. After the fix, the
  rev4.1 mock body-slots.csv is a 2,359,296 B zero CSV (SHA256 `fe45afad…`) produced
  by the mock adb, and the gate audit log shows no ACQUIRE after 04:10.
- rev4.1 Phase D has **not** been run. rev4.1 Phase B is **not** judged yet.
- Device contact is stopped until the owner decides. No adb, no gate, no build was
  run for this record.

## 6. Captured files

| file | what it is |
| --- | --- |
| `audit_window.txt` | the 04:07:32–04:08:19 audit.log lines and the "no ACQUIRE in 04:17–04:22" check |

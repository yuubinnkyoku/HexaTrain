# NPU gate incident, 2026-12-02 01:21–01:24

Recorded because §0-6 of the gate rules says: on any sign that the gate is not
doing its job — an orphan token, a status inconsistency, a stranger process — stop
touching the device and report.

**Nothing was deployed and nothing was probed.** The one diag5 attempt aborted at
the Tier 2 identity read, before section 2 of the script. The session is *not*
consumed: no build reached the device, no FastRPC call was made, no D8 slot was
written.

## 1. What the attempt saw

`bash /d/npu-gate/gate.sh with --project hexatrain-d8-diag5 --min-mem 4 -- bash scripts/run_d8_diag5.sh`
(pid 5290, acquired 01:22:32, released 01:23:20):

```
[gate] 自動回収: 999999秒無応答のロックを回収しました（audit.log参照）
[gate] MemAvailable=10GB >= 4GB OK
=== 1. Tier 2 identity ===
online_endpoints=1
* daemon not running; starting now at tcp:5037
could not read ok from ADB Server
* failed to start daemon
adb.exe: cannot connect to daemon
endpoint=<redacted-endpoint> serialno=324753221196 boot_serialno= qemu=
D8_DIAG5_STOP stable identifier mismatch or empty
```

The gate's own `MemAvailable` read succeeded milliseconds earlier, so adb was working
for the gate and then stopped working for the run. `boot_serialno` came back empty,
the fail-closed identity check refused, and the script exited 10 — which is the
behaviour the pre-registration asks for.

## 2. Why the "999999 秒無応答" is not a stale lock

`gate.sh` computes lock age with `stat -c %Y "$LOCK/heartbeat"`, and returns
**999999** when that `stat` fails:

```sh
hb_age() {
  t="$(stat -c %Y "$LOCK/heartbeat" 2>/dev/null)" || { echo 999999; return; }
  ...
}
```

`acquire()` creates the directory and *then* writes the heartbeat:

```sh
if mkdir "$LOCK" 2>/dev/null; then
  ... : >"$LOCK/heartbeat" ...        # heartbeat written after the mkdir
```

So between the `mkdir` and the heartbeat write the lock exists with **no heartbeat
file**, and any concurrent `acquire()` that fails its own `mkdir` in that window
computes 999999 s, exceeds `STALE_AUTO=900`, and **steals a lock whose owner is
alive**. A missing heartbeat is indistinguishable from a 999999-second-old one.

## 3. What the audit log shows

```
[01:21:21] FORCE_RELEASE pid=10004 victim_project=haruvoice
[01:21:32] ACQUIRE project=c72 pid=3188
[01:22:13] RELEASE project=c72 pid=3188
[01:22:16] AUTO-STEAL age=999999s victim_project=inkling2 victim_pid=1521
[01:22:16] ACQUIRE project=inkling2 pid=1521
[01:22:32] ACQUIRE project=hexatrain-d8-diag5 pid=5290
[01:23:20] RELEASE project=hexatrain-d8-diag5 pid=5290
[01:23:22] ACQUIRE project=c72 pid=10153
```

Three things, all factual from the log alone:

1. **A live lock was stolen.** `AUTO-STEAL ... victim=inkling2` is immediately
   followed by `ACQUIRE project=inkling2` — the victim acquired again one second
   later, i.e. it was running, not dead.
2. **Two holdings overlap.** `inkling2` acquires at 01:22:16 and this project
   acquires at 01:22:32, with **no `RELEASE project=inkling2` between them**. In the
   audit record the two holders are simultaneous, which is the one condition the
   gate exists to prevent.
3. **A third party force-released an active lock.** `FORCE_RELEASE pid=10004
   victim=haruvoice` at 01:21:21 is not this session (this session's gate pid was
   5290). `release --yes` is documented as usable only after confirming the holder
   is dead.

A transient `gate status` at 01:23:21 also showed `lock: HELD project= pid=` —
a lock directory with no owner recorded — while the device token named
`haruvoice`.

## 4. Consequence

- The attempt is **INVALID** by the pre-registration's own rule (identity
  failure); it is not a FALSIFIED result and carries no interpretation.
- The gate's exclusion guarantee was not intact during this window, so a device run
  taken now would be exactly the two-holder risk the gate exists to remove.
  Per §0-6 the device is therefore left alone until the gate is repaired.
- `MemAvailable` fell to 176 MB at 01:02 and the adb daemon died around the same
  period; the host was under memory pressure from other projects throughout.

## 5. Proposed repair (not applied)

Not applied here: `gate.sh` is shared infrastructure and editing a shell script
while other `gate.sh` processes are running can corrupt their parse. Proposed:

1. Make `hb_age` distinguish "no heartbeat yet" from "very old": treat a missing
   heartbeat as age 0 for the first `STALE_AUTO` seconds after `mkdir` (e.g. fall
   back to `stat -c %Y "$LOCK/since"`), and only then as stale.
2. Or publish the lock atomically: write the files in a temporary directory and
   `mv` it into place, so the lock never exists in a half-initialised state.
3. Re-run `bash /d/npu-gate/self-test.sh` and require ALL PASS afterwards.
4. Repair the current state only after confirming no holder is alive
   (`gate.sh status`, then `release --yes` if genuinely orphaned).
5. Start the adb server deliberately (`adb start-server`) inside the gate before
   the next measurement.

The run script has already been hardened for (5): it bootstraps the adb server and
retries the server check up to 5 times before the identity read, still entirely
inside the gate.

## 6. Captured files

| file | what it is |
| --- | --- |
| `gate_status_at_0123.txt` | `gate.sh status` at 01:23:21, showing the empty-project lock |
| `gate_status_at_0125.txt` | `gate.sh status` at 01:25:05, after `haruvoice` reacquired at 01:23:47 |
| `audit_tail.txt` | the last 30 lines of `/d/npu-gate/audit.log` |

## 7. Repair applied — 2026-12-08 00:48

Applied by the owner's delegate after the owner confirmed the ordering
(gate repair before any D8 work). `gate.sh` is shared infrastructure, so the
edit was made while `gate.sh status` reported `lock: free` and no other
`gate.sh` process was mid-run.

### 7.1 What changed

`hb_age()` no longer treats a missing heartbeat as 999999 seconds:

```sh
hb_age() {
  local t
  if t="$(stat -c %Y "$LOCK/heartbeat" 2>/dev/null)"; then
    echo "$(( $(now) - t ))"
    return
  fi
  if t="$(stat -c %Y "$LOCK/since" 2>/dev/null)"; then
    echo "$(( $(now) - t ))"
  else
    echo 999999
  fi
}
```

This is option 1 of §5. `status` now also reports which file the age came
from (`age=2s src=heartbeat` / `src=since(heartbeat未作成)`), so a
half-initialised lock is visible instead of looking like a very old one.

Option 2 (atomic publish via `mv`) was **not** applied. It is a larger change
to the acquisition path and option 1 already removes the defect; noted here so
the choice is explicit rather than implied.

### 7.2 The test that would have caught it

`self-test.sh` passed 12/12 against the defective `gate.sh`, because no case
constructed a lock without a heartbeat. Four cases were added **before** the
fix and three of them failed against the old code:

| case | asserts | old code | new code |
| --- | --- | --- | --- |
| [4b] | a lock with no heartbeat but a fresh `since` is not stolen | **FAIL** (stolen) | PASS |
| [4c] | a genuinely old lock with no heartbeat is still reclaimed | PASS | PASS |
| [4d] | a half-initialised lock older than `STALE_AUTO` is reclaimed (no deadlock) | PASS | PASS |
| [4e] | a fresh heartbeat beats an old `since` | PASS | PASS |

The failing-before/passing-after pair is the actual evidence; `ALL PASS` on its
own would not have been.

### 7.3 Verification

`bash /d/npu-gate/self-test.sh` → `PASS=19 / FAIL=0`, `ALL PASS`, repeated
across runs. The repair is a 14-line diff in `hb_age` plus the `status` display;
`gate.sh.bak.20261208` and `self-test.sh.bak.20261208` hold the pre-repair files.

### 7.4 Two pre-existing flakes in `self-test.sh`, not fixed here

Both predate this repair and are independent of the lock-age logic. Recorded
rather than silently widened, because a suite that occasionally reports a false
failure trains people to ignore it:

1. **[3] `打ち切りが遅すぎ`** — the waiter polls in `step=1` increments and can
   overshoot its 2 s deadline by one tick under load, so `t1-t0` occasionally
   reads 5 instead of ≤4. Observed 1 time in 9 full runs.
2. **[4] `ハートビートが動き続けている(age=-1s)`** — the case kills the holder
   then sleeps 2 s, but the killed subshell's `:` redirection can bump the
   heartbeat's mtime one tick later, and `stat -c %Y` truncation can then yield
   `age` of 1 or even -1. Observed 1 time in 4 runs.

Neither can mask the defect this section repairs: [4b] is deterministic and
failed 3/3 against the old code.

### 7.5 Consequence for the D8 session

The exclusion guarantee was restored before any device work, so the "the gate
was not intact" objection no longer applies to a future D8 run. The D8 run
itself is **not** authorised or consumed by this repair.

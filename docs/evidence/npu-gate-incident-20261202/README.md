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

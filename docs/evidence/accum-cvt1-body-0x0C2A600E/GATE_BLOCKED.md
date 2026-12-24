# ACCUM-CVT1 Phase D — BLOCKED before the session (device unreachable)

Date: 2026-12-24 JST. Phase B PASS record: `8b1b8e7`.
**No session, identity call, or body was executed. This is not a
scientific result and no measured trial retry was consumed.**

## What happened

1. First invocation set `NPU_ADB_SERIAL` to the previously live
   endpoint. Gate ACQUIRE 00:06:58 → MEM_UNREACHABLE after 60s →
   RELEASE 00:07:56, exit76. No inner session started.
2. Retry with `NPU_ADB_SERIAL` unset (runner auto-selects the single
   online endpoint): gate ACQUIRE 00:36:40 → MEM_UNREACHABLE after 60s
   → RELEASE 00:37:38, exit76. No inner session started.
3. The gate-holder `llada` also repeatedly got MEM_UNREACHABLE from
   00:38 onward. `gate status` at 00:37–07:31 showed "端末到達不能"
   (MemAvailable unavailable). A gate-mediated `adb devices` showed no
   devices; reconnect to the previous endpoint timed out; local-subnet
   ping/port5555 checks found no adb endpoint. `adb mdns services`
   listed nothing.
4. We waited until 07:31 JST and then stopped the watcher. The device
   never returned.

`gate-abort-session.txt` is the (second) runner output: only preflight
and the gate's `GATE_MEM_LOW` message. `gate-abort-audit.txt` records
the two trial gate ACQUIRE/RELEASE rows and the `hexatrain-accum-cvt1-diag`
rows (used only with `--min-mem 0` to list/reconnect adb; not trial
measurements).

(The file was named `gate-abort-session.log` at the time of the
blocked record and was renamed to `.txt` in the following ns-1 Phase A
branch after the tracked-binary audit rejected the `.log` extension;
the historical `session.txt` listing mentions the old name.)

## Required to continue

Reconnect the NX741J to ADB (or fix its endpoint/network), then re-run
the unchanged runner:
```bash
bash scripts/run_accum_cvt1_body.sh > docs/evidence/accum-cvt1-body-0x0C2A600E/session.txt 2>&1
```
Budget accounting: the two gate attempts aborted in the gate's
pre-command memory check, so **0 sessions /0 identity calls /0 body
runs** occurred. The planned 1 build was already done; this is an
infrastructure BLOCKED state, not `B3_R2_ACC_UNPROVEN` evidence.

# N1 Mode 48 run — terminal record

Run: 2026-12-19. One gate acquisition, one session, one identity call, one
body invocation, zero retries. Binding registration:
[docs/hmx-v81-n1-acc-probe-device-prereg.md](../../hmx-v81-n1-acc-probe-device-prereg.md)
(revision 1); Phase B PASS was recorded (worklog §84) before the session.

**Terminal class recorded by the registered stop rule: `N1_CONTRACT_FAILED`.
No numeric interpretation. No retry.**

The session is a **wrong-mode invocation**, not an N1 observation: the
runner invoked the host with `6 47` (Mode 47, C2) instead of `6 48` (Mode 48,
N1). The N1 contract/report therefore did not run at all; the raw output
contains only the C2 report (`c2_*`), not an `n1_label`. The runner saw no
`n1_contract=PASS` and stopped with `STOP_STATUS=2`. This is an operator
script error in DSH's prep, **not an environment INVALID**, and it consumes
the one N1 session. **The N1 battery executed 0 of the 7 registered
conditions.**

## 1. Raw evidence (first)

The actual body invocation produced **Mode 47**, verified by the raw stdout:

```
q=6 mode=47 a=1.015625 scale=64 oracle=1.031494140625
c2_contract=PASS first_bad=ok
c2_label=C2_MINIMAL_SEQUENCE_SUPPORTED
```

No line beginning `n1_` appears in `body-stdout.txt` (including no
`n1_label`, no `n1_contract`, no `n1_slots`). The runner transcript says:

```
=== 5. N1 body (q=6, mode=47), one run, no retry ===
N1_BODY_RUN rc=0 file=.../body-stdout.txt
N1_BODY_STOP contract gate did not pass; no numeric interpretation
...
N1_BODY_SESSION_COMPLETE STOP_STATUS=2
```

The `body-slots.csv` and `body-meta.csv` files are 0 bytes because the
runner searched for `n1_slots=`/`n1_meta=` and found none; the raw
`body-stdout.txt` instead contains C2 `c2_slots`/`c2_meta` from the wrong
mode. Those are **not** N1 evidence and are not interpreted here. The
wrong-mode C2 output is also **not** a registered C2 rerun and is not used
to change the C2 label.

## 2. Session facts

| step | result |
| --- | --- |
| gate | `bash /d/npu-gate/gate.sh with --project hexatrain-n1-acc-probe --min-mem 1 -- bash scripts/run_n1_body.sh`; ACQUIRE **21:47:31 JST** → RELEASE **21:47:55 JST**, pid 434; gate wrapper exit **4** due script stop (`STOP_STATUS=2`), not GATE_LOST (`gate_audit_excerpt.txt`) |
| lock ownership | `lock_owner=hexatrain-n1-acc-probe expected=hexatrain-n1-acc-probe` → `N1_BODY_LOCK_OK` |
| adb bootstrap | `adb_server=OK attempt=1` |
| Tier 2 identity | `online_endpoints=2`; selected via `NPU_ADB_SERIAL`; `serialno=324753221196 boot_serialno=324753221196 qemu=` → `N1_BODY_DEVICE_OK` |
| mem pre-flight | `mem_available_kb=7945068` → `N1_BODY_MEM_OK` |
| deploy + digest | skel `3ad460d7…53e1c8` (67,736 B), host `24be3bdb…b035e6`, stub `04539410…25706b1` all equal → `N1_BODY_DIGEST_OK` |
| identity run | `build_id=0x0c2a6003`, `IDENTITY_OK=PASS`, `exit_code=0` |
| body invocation | host exit 0, `q=6 mode=47` (wrong), C2 report only; no N1 contract/label |
| stop rule | runner saw no `n1_contract=PASS` → `STOP_STATUS=2`, wrapper exit 4; no retry |
| gate status snapshot | `lock: HELD project=hexatrain-n1-acc-probe pid=434 since=21:47:30`; `token: ... pid=434`; `mem: MemAvailable=8 GB (8523924 kB)` |
| run clock | start `2026-12-19T12:47:33Z`, end `2026-12-19T12:47:54Z`, `stop_status=2` |

## 3. Root cause and residual state

- **Cause in the registered runner:** `scripts/run_n1_body.sh` retained the
  C2 invocation argument `./hexatrain_hmx_acc_residual_test 6 47` instead of
  `6 48` when the runner was copied from C2. Its heading/labels say N1 and
  its gate project/digests are N1's, but the actual mode argument was 47.
  This is a deterministic DSH preparation mistake, not a device, RPC, gate
  or build failure: identity and all deployed digests matched.
- **N1 execution count:** 0 of 7 conditions; no N1 `mxclracc`, MMA, Convert,
  store, model comparison or N1 label. The wrong-mode Mode 47 path did
  execute its C2 sequence (the raw C2 line says `c2_label=C2_MINIMAL_SEQUENCE_SUPPORTED`);
  this is unregistered and not a scientific result for C2 or N1.
- **Budget consumed:** 1 build (Phase A), 1 gate acquisition, 1 device
  session, 1 identity call, 1 body invocation, **0 retry**. No rerun and no
  additional device contact. The N1 label is `N1_CONTRACT_FAILED`.
- **Labels:** `B3_R2_SYNC_UNPROVEN` unchanged; C2 remains
  `C2_MINIMAL_SEQUENCE_SUPPORTED` from rev4; D8 remains
  `D8_NO_VIOLATION_OBSERVED`. **N1: `N1_CONTRACT_FAILED`.**

## 4. Evidence files

Run: `session.txt` (endpoint/worktree redacted), `body-stdout.txt`,
`body-slots.csv` (0 B), `body-meta.csv` (0 B), `identity.txt`,
`run_utc.txt`, `gate_status.txt`, `gate_audit_excerpt.txt`, `device_dir.txt`,
this READINGS.md. Pre-run: `skel.bin`, hashes, `audit.txt`,
`disasm-handler.txt`, `nm.txt`, `README.md`, `PREVALIDATION.md`,
`expected-digests.csv`, `battery-design.csv`.

`session.txt` sha256: `94846a85270bba3e0b627c0baf931eade8b6fc8d2b87991ddb9f9768859523c3`.
The raw wrong-mode `body-stdout.txt` must be preserved as-is; its `c2_*`
fields are not N1 results. Phase E is pending an owner/Vibe decision after
this stop.

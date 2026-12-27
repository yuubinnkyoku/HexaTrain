# ts-1 Phase D run result — CONTRACT_FAILED (sentinel collision), no retry

Date: 2026-12-28 JST. Branch `codex/hmx-ts1-20261228`, Phase B PASS
commit `8b70e94`. One authorized body session; **no retry**. 

## Official terminal (fail-closed)

**`B3_R2_TRAINSTEP_CONTRACT_FAILED`** — `ts1_contract=FAIL
first_bad=sentinel`, `sentinel_hits=2`, metadata failure code **6**
(`HMX_RS_FAIL_COUNTS`). `TS1_BODY_RUN rc=8`,
`TS1_BODY_SESSION_COMPLETE STOP_STATUS=1`. No numeric band verdict
is declared; the contract is the gate.

- run start `2026-12-27T18:41:52Z`, end `2026-12-27T18:42:42Z`.
- `ts1_rpc_status=0`, `ts1_capture=1`, `results_ok=1`;
  `ts1_rpc` did execute one body (`HMX_EXECUTED=PASS hmx_executed=1
  trials=1`, `exit_code=8`).
- identity `IDENTITY_OK=PASS`, serial `324753221196`, build id
  `0x0C2A6011` MATCH, digest MATCH for skel/host/stub.
- guards vtcm=3, l2=3, untouched=1, guard echoes 0x5a5a5a5a, address
  gate=0x1f; restore pre=post=weight=0x871B4A45, match=1;
  `total_sync=10946`, `init_sync=2`, iters=completed=gate=24.
- all result ints in `[0,65535]`; all 24 P/B per-step and cumulative
  count blocks equal the frozen contract; unused metadata tail is zero.
  The first failing item is sentinel only.
- **The host did not evaluate the bands because `contract_ok` was
  false.** Its printed `all_p_band_ok=1 b_norm_all=1 b_ftz_all=1
  b_branch=0 hard_ok=0 p_final=0` are initialization defaults, not a
  band result. No numeric interpretation is part of the terminal.

## Sentinel detail

Both hits are legitimate output positions (the result-fill loop writes
all 1024 cells of each step unconditionally):

| result slot | step/arm | row,col | raw f16 |
| ---: | --- | --- | ---: |
| 18408 | P t=18 | 31,8 | `0xa5a5` |
| 22351 | P t=22 | 26,15 | `0xa5a5` |

The ordinary sentinel is `0xA5A5`, so the generic "any result equals
sentinel" check counted two real f16 values as missing. The two
device cells are 5 and 11 ULP from the DSH model's P values
(`0xa5a0`/`0xa5ac`) and are consistent with the observed P drift; this
supports a true collision rather than an unfilled result, but it does
not change the frozen contract. **No post-hoc contract relaxation is
applied and the run is not repeated.**

## Non-gating postmortem (diagnostic only)

DSH recomputed the frozen relL2 definition from `body-slots.csv` and the
committed oracles after the run solely to characterise the collision.
This is **not** a terminal verdict; Vibe Phase E remains authoritative.

- P: all 24 in band; actual/pred ratio 0.9739–1.1834; t24
  `relL2=0.00180640306 < 0.05`.
- B normal: all 24 in band; actual/pred ratio 0.9196–1.1113; t24
  `relL2=9.70795214e-6`.
- B FTZ: not in band (ratio ~0.0028–0.0054 of the FTZ prediction);
  nominal diagnostic branch would be normal/1.
- All other fixed metadata and count checks matched in a manual
  cross-check. These facts explain why the sentinel collision matters:
  the numeric data look healthy, but the registered contract failed
  and is fail-closed.

## Gate attempts and redaction

Two initial runner attempts returned exit **76** (`GATE_MEM_LOW`)
inside gate's memory-reachability check, before the command (no
session, identity or body; no `run_utc`). They used stale
`NPU_ADB_SERIAL`; both are preserved as `session-gate-abort1.txt` and
`session-gate-abort2.txt` and in `D:\npu-gate\audit.log`
(MEM_UNREACHABLE). After unsetting it, the gate found one online
endpoint, MemAvailable=3GB and the single body session ran. These were
pre-session gate aborts, not body retries. No further device contact.

`scripts/verify.ps1 -Profile Fast` after the run: **PASS** (10 PASS / 0 FAIL / 21 SKIP; secret-path-audit passed). Summary: `verify-fast-after-run-summary.txt`.

The session's raw endpoint was replaced by `<redacted-endpoint>` and
the local worktree prefix by `<worktree>` before commit; the numbers
are unchanged. `body-digests.csv` anchors the post-redaction files.
`gate_status.txt` (taken while held) shows
`lock: HELD project=hexatrain-ts1 ... MemAvailable=3GB`.

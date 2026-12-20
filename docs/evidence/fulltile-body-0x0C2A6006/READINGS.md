# Full-tile rev1 Mode 49 run — terminal record

Run: 2026-12-20 12:44–12:47 JST. One gate acquisition, one session, one
identity call, one Mode 49 body invocation, zero retries. Binding
registration:
[docs/hmx-v81-fulltile-device-prereg-rev1.md](../../hmx-v81-fulltile-device-prereg-rev1.md).
Phase B PASS was recorded at commit `de03978` before the run.

**Terminal class: `B3_R2_OPERAND_SUPPLY_BLOCKED`. No numeric interpretation.
No retry.**

## 1. Raw evidence (first)

```text
ft_rpc_status=0
ft_capture=1
ft_contract=FAIL first_bad=stream_counts
ft_selector mode=49 q_echo=6 subcases=2
ft_schema=0x0c2a5009 expected=0x0c2a5009
ft_counts total mxclracc=2 mma=4 convert=4 store=4
ft_counts_p mxclracc=1 mma=1 convert=2 store=2
ft_counts_b mxclracc=1 mma=3 convert=2 store=2
ft_recon loops=2 vectors=32
ft_rs=0x0001,0x1000 bias_sets=0,1 bias_loads=2
ft_guards vtcm=0x3 l2=0x3 untouched=1 sentinel_hits=0
ft_guard_echo vtcm=0x5a5a5a5a l2=0x5a5a5a5a expected=0x5a5a5a5a
ft_failure=0 first_bad_word=0x00000000 address_gate=0x0000001f cleanup=0 results_ok=1
ft_build_id dsp=0x0c2a6006 dsp2=0x0c2a6006 host_expected=0x0c2a6006
ft_operand_log 0x46543001,0x46543002,0x46543003 len=3
ft_restore fnv_pre=0x8b88609f fnv_post=0x8b88609f wgt=0x8b88609f match=1
ft_stream midkernel_tiles=4 midkernel_vectors=48 prologue_tiles=5 prologue_vectors=80 sync_count=14
ft_fnv p_act=0xc6231266 p_wgt=0x8b88609f ahi=0xc6231266 alo=0x3b2d22d2 whi=0x8b88609f wlo=0xa66af695
ft_label=B3_R2_OPERAND_SUPPLY_BLOCKED
```

Every other contract field printed passed, including counts, identity,
guards, untouched, sentinel hits, address gate, operand log, restore checksums,
sync count, FNVs. The **only failing gate** was `stream_counts`: the handler
reported `ft_stream midkernel_tiles=4` where the registered value is **3**
 (`midkernel_vectors=48`, prologue 5/80 are correct). Because the contract
gate failed, host observation was not computed: the `ft_subcase ...` and
`ft_numeric ...` lines are their zero-initialized default, not a measurement.
Digest lines are raw only and are not interpreted. `ft_label` is the
registered structural stop class, not a numeric result.

The runner recorded:

```text
FT_BODY_RUN rc=8 file=.../body-stdout.txt
FT_BODY_STOP body returned rc=8; the budget has no retry
FT_BODY_SESSION_COMPLETE STOP_STATUS=1
```

Runner exit 4, gate wrapper exit 4 (`STOP_STATUS=1`), not GATE_LOST.

## 2. Cause

This is a **DSH bookkeeping bug in the new Mode 49 handler**, not a device,
RPC, gate, identity or build failure. In `hmx_mode49_ft.h`:

- the first stream copy (Wlo) does `++midkernel_tiles` → 1 (correct);
- after the Alo + Whi restores the code does
  `++midkernel_tiles; midkernel_tiles += 2;` → 1+1+2 = **4**,
  whereas the registered three stream tiles are 3.

The tile transfers actually performed are three; only the counter variable is
wrong. The pre-registered classification is first-match and host-fail-closed:
the contract's `stream_counts` gate fails first (after restore checks) and
the recorded terminal class is **`B3_R2_OPERAND_SUPPLY_BLOCKED`**. By the
registration there is **no numeric interpretation** of this run, even though
the raw slots happen to be present. No retry is allowed.

## 3. Session facts

| item | value |
| --- | --- |
| preflight | **PASS**, L186 exact `... test 6 49"`; old arguments absent |
| gate | ACQUIRE 12:44:38 JST → RELEASE 12:46:53 JST, pid 1787, gate wrapper exit 4 |
| identity | build_id `0x0c2a6006` MATCH, IDENTITY_OK=PASS, deploy 3 digests equal |
| memory | `mem_available_kb=9914404`, gate snapshot MemAvailable=9 GB (9999848 kB) |
| run clock | start `2026-12-20T03:44:42Z`, end `2026-12-20T03:46:49Z`, `stop_status=1` |
| body | q=6 mode=49, host returned rc=8 (contract failure), rpc_status=0, capture=1 |
| budget | **1 build / 1 gate / 1 session / 1 identity / 1 body / 0 retry — consumed** |

Gate snapshot:

```text
== NPU gate status 2026-12-20 12:45:34 ==
lock:   HELD project=hexatrain-fulltile-rev1 pid=1787 since=2026-12-20 12:44:36 age=1s src=heartbeat
token:  hexatrain-fulltile-rev1 pid=1787 at=2026-12-20 12:44:36
mem:    MemAvailable=9 GB (9999848 kB)
```

## 4. Evidence

Run files: `session.txt` (endpoint/worktree redacted), `body-stdout.txt`
(32,544 B), `body-slots.csv` (6,144 fields), `body-meta.csv` (56 fields),
`identity.txt`, `run_utc.txt`, `gate_status.txt`, `gate_audit_excerpt.txt`,
`device_dir.txt`. Hash of the raw run files:
`body-stdout.txt` `57a2c42c…d406f4a7`, `body-slots.csv`
`a67f1e02…2d701fd`, `body-meta.csv` `a1034de6…0157438c`,
redacted `session.txt` `d80ed186…d31390eb`.

No source, binary, metadata or label from rev1 is changed by this record.
The Mode 49 source bug is recorded for a future new registration; there is
no re-run in this branch.

## 5. Labels

- **full-tile rev1 terminal: `B3_R2_OPERAND_SUPPLY_BLOCKED`**
- `B3_R2_SYNC_UNPROVEN` remains the pre-run label (the supply/sync gate was
  not reached as a pass).
- Unchanged: `B3_R2_SYNC_UNPROVEN`, C2 `C2_MINIMAL_SEQUENCE_SUPPORTED`, D8
  `D8_NO_VIOLATION_OBSERVED`, rev1 N1 `N1_CONTRACT_FAILED`, rev2 N1
  `N1_ACC_UNMODELED`, rev3 N1 `N1_ACC_BOUNDARY_DEVIATION_UNMODELED`.

Phase E independent post-validation: **PASS** — see
[POSTVALIDATION.md](POSTVALIDATION.md). The terminal class
`B3_R2_OPERAND_SUPPLY_BLOCKED` is confirmed; the recorded offline census is
planning-only and does not change the classification.

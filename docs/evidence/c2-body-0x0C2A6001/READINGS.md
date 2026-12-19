# C2 Mode 47 body run (stamp 0x0C2A6001) — run record and terminal class

Run: 2026-12-19. One gate acquisition, one session, one identity call, **one
body run (q=6, mode=47)**, zero retries. Binding pre-registration:
[docs/hmx-v81-cand-c-c2-device-prereg.md](../../hmx-v81-cand-c-c2-device-prereg.md),
revision 3 (`3b44662`, Phase B record `e93507a`).

**Terminal class (prereg §9/§10): `C2_PREREG_CONTRACT_FAILED`.** The host
contract gate failed at `vtcm_guard`. By §9/§10 **no numeric interpretation is
made**; the registered sequence was not shown to be the contract-valid
sequence. This is not an environment INVALID: RPC and identity passed, the
deployed hashes matched, one run executed, cleanup was 0, and there was no
GATE_LOST. **No retry was made and the budget has no retry.**

## 1. The session

| step | result |
| --- | --- |
| gate | `bash /d/npu-gate/gate.sh with --project hexatrain-c2-body --min-mem 1 -- bash scripts/run_c2_body.sh`, `NPU_ADB_SERIAL` set (endpoint redacted); ACQUIRE 15:44:08 JST → RELEASE 15:45:06 JST (`gate_audit_excerpt.txt`); gate wrapper exit **4** = the script's stop-rule exit, not GATE_LOST |
| lock ownership assert | `lock_owner=hexatrain-c2-body expected=hexatrain-c2-body` → `C2_BODY_LOCK_OK` |
| adb bootstrap | `adb_server=OK attempt=1` |
| Tier 2 identity | `online_endpoints=3`; selected endpoint via `NPU_ADB_SERIAL`; `serialno=324753221196 boot_serialno=324753221196 qemu=` → `C2_BODY_DEVICE_OK` |
| mem pre-flight | `mem_available_kb=6751436` → `C2_BODY_MEM_OK` |
| deploy + digest | skel `a2458f60…6e555f`, host `36dd6e09…9364e50`, stub `04539410…25706b1` all equal the registration → `C2_BODY_DIGEST_OK` |
| identity run (`6 30 -strict-build-id`) | `build_id=0x0c2a6001 dsp_build_id=0x0c2a6001 build_id_status=MATCH`, `IDENTITY_OK=PASS`, `exit_code=0` |
| body run | host stdout `exit_code=8` (verdict/contract failure after execution); `c2_rpc_status=0`, `c2_capture=1`, `c2_cleanup=0`, `c2_results_ok=1` |
| stop rule | contract gate did not pass → script `STOP_STATUS=1`; **no retry** |
| gate status snapshot (in session) | `lock: HELD project=hexatrain-c2-body pid=709 since=2026-12-19 15:44:06 age=2s src=heartbeat`; `token: hexatrain-c2-body pid=709 at=2026-12-19 15:44:06`; `mem: MemAvailable=6 GB (6764028 kB)` |
| post-session gate status | `lock: free`, `token: (none)` |
| run clock | `run_utc.txt`: start `2026-12-19T06:44:13Z`, end `2026-12-19T06:45:03Z`, `stop_status=1` |

`session.txt` is redacted (ADB endpoint → `<redacted-endpoint>`, worktree
prefix → `<worktree>`); the other raw outputs are verbatim.

## 2. Observed C2 evidence (raw first)

| field | observed |
| --- | --- |
| `c2_contract` | **FAIL** `first_bad=vtcm_guard` |
| `c2_guards` | **vtcm=0x0** (both bits failed), **l2=0x0** (both bits failed), untouched=1 |
| `c2_failure` | 7, `GUARD` |
| `c2_first_bad` | region=1 (VTCM guard_lo), word=`0x0000` |
| `c2_label` | **`C2_PREREG_CONTRACT_FAILED`** |
| `c2_observed_sha256_p` | `8bf9e9616e904d3eff13e00361ec04eb37f966553313e525b9d5a7646c3e513c` |
| `c2_observed_sha256_x` | `3fcddb24e66920f21ff2818aea0f3003f344ac006b546047e3151e6bce1a3309` |
| `c2_expected_sha256_p` | `f0d5969d7e978e828f75f088aba27b17e8a1de77577ec2ff547dc91badb8ee7e` |
| `c2_expected_sha256_x` | `3fcddb24e66920f21ff2818aea0f3003f344ac006b546047e3151e6bce1a3309` |
| `c2_digest_match` | p=0, x=1 |
| `c2_counts` | mxclracc=1 mma=1 convert=2 store=2 copy_loops=1 copy_vectors=16 bias_sets=2 readbacks=2 bias_loads=2 |
| `c2_rs` | `0x0001,0x1000` |
| `c2_bias_sets` | `0,1` |
| `c2_store_addresses` | `6144,6144` |
| `c2_weight_tail` | pre=0xa141c3c9 post=0xa141c3c9 fnv_act=0xc6231266 fnv_wgt=0x8b88609f |
| `c2_address_gate` | `0x1f` (expected 0x1f) |
| `c2_schema` | `0x0c2a5004` (expected 0x0c2a5004) |
| `c2_build_id` | dsp=0x0c2a6001 dsp2=0x0c2a6001 host_expected=0x0c2a6001 |
| `c2_cleanup` | 0 |
| `c2_results_ok` | 1 |

The host does not run the §9 classifier once the contract gate fails;
`c2_observation` therefore is the all-zero placeholder printed by the
reporting path, not a census. **No §9 class other than
`C2_PREREG_CONTRACT_FAILED` is produced.**

Offline raw comparison, for re-analysis only and **not used for a verdict**:
X equals its expected array on all 1,024 cells; P equals the rev3 exact array
on 1,023 cells. The one differing decoded cell is 260 (`s=8, o=4`): observed
`0x27D6`, rev3 exact expectation `0x27D5` (+1 ULP). This comparison does not
override the contract stop.

## 3. Critical interval and budget

- The single C2 body call executed the critical interval **once** (cumulative
  C2: 1): metadata `mxclracc=1 mma=1 convert=2 store=2`, copy loop 1 /
  vectors 16, Rs `0x0001` then `0x1000`, both stores 6144. This is the first
  C2 critical-interval execution.
- **Budget consumed**: 1 build (Phase A), 1 gate acquisition, 1 device
  session, 1 identity call, 1 body run, 0 retries. That is the whole ceiling.
  Because the cause is a contract failure, not an environment INVALID, the
  standing-approval exception for one more session does **not** apply.
- Stop: no retry, no diagnostic run, no second build. Next action is
  re-analysis of the contract failure (offline), not a rerun.

## 4. Evidence files

Pre-run: `skel.bin`, `skel.sha256`, `host.sha256`, `stub.sha256`, `audit.txt`,
`disasm-handler.txt`, `disasm-build-operands.txt`, `disasm-pack-tile.txt`,
`nm.txt`, `README.md`, `PREVALIDATION.md`.

Run: `identity.txt`, `body-stdout.txt`, `body-slots.csv`, `body-meta.csv`,
`run_utc.txt`, `gate_status.txt`, `gate_audit_excerpt.txt`, `device_dir.txt`,
`session.txt`, `READINGS.md`.

## 5. Labels

| label | after this run |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | unchanged |
| `C2` | **`C2_PREREG_CONTRACT_FAILED`** (terminal class of §9; no numeric interpretation) |
| D8 | `D8_NO_VIOLATION_OBSERVED` (unchanged) |

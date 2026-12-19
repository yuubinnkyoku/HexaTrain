# C2 Mode 47 revision 4 run (stamp 0x0C2A6002) — run record and result

Run: 2026-12-19. One gate acquisition, one session, one identity call, **one
body run (q=6, mode=47)**, zero retries. Binding pre-registration:
[docs/hmx-v81-cand-c-c2-device-prereg.md](../../hmx-v81-cand-c-c2-device-prereg.md)
revision 4; Phase B PASS recorded at commit `07981a3`.

**Terminal class (prereg §9/§7): `C2_MINIMAL_SEQUENCE_SUPPORTED`.**
The host contract PASS; the four guards are intact; all 1,024 cells are inside
their registered expectation (cell 260 = allowed `0x27D6`). **No non-zero C2
signature and no C1 signature were observed.** This is evidence for the
registered one-build / one-interleaving / one-distance condition; it is not
`PROVEN`, not a full-tile claim, and makes no performance claim.

## 1. The session

| step | result |
| --- | --- |
| gate | `bash /d/npu-gate/gate.sh with --project hexatrain-c2-body --min-mem 1 -- bash scripts/run_c2_body.sh`; ACQUIRE **17:58:45 JST** → RELEASE **17:59:10 JST**, pid 1579; gate wrapper exit **0** (`gate_audit_excerpt.txt`) |
| lock ownership assert | `lock_owner=hexatrain-c2-body expected=hexatrain-c2-body` → `C2_BODY_LOCK_OK` |
| adb bootstrap | `adb_server=OK attempt=1` |
| Tier 2 identity | `online_endpoints=3`; selected via `NPU_ADB_SERIAL`; `serialno=324753221196 boot_serialno=324753221196 qemu=` → `C2_BODY_DEVICE_OK` |
| mem pre-flight | `mem_available_kb=2723008` → `C2_BODY_MEM_OK` |
| deploy + digest | skel `bf456532…386759` (34,936 B), host `008495c1…b0dba`, stub `04539410…25706b1` all equal the registration → `C2_BODY_DIGEST_OK` |
| identity run (`6 30 -strict-build-id`) | `build_id=0x0c2a6002 dsp_build_id=0x0c2a6002 build_id_status=MATCH`, `IDENTITY_OK=PASS`, `exit_code=0` |
| body run | host stdout `exit_code=0`, `c2_rpc_status=0`, `c2_capture=1`, `c2_cleanup=0`, `c2_results_ok=1` |
| stop rule | contract PASS → `STOP_STATUS=0`; **no retry** |
| gate status snapshot (in session) | `lock: HELD project=hexatrain-c2-body pid=1579 since=2026-12-19 17:58:43 age=0s src=heartbeat`; `token: hexatrain-c2-body pid=1579 at=2026-12-19 17:58:43`; `mem: MemAvailable=2 GB (2685360 kB)` |
| run clock | `run_utc.txt`: start `2026-12-19T08:58:48Z`, end `2026-12-19T08:59:09Z`, `stop_status=0` |

The session record `session.txt` is redacted (ADB endpoint →
`<redacted-endpoint>`, worktree prefix → `<worktree>`); the other raw outputs
are verbatim.

## 2. Observed C2 evidence (raw first)

| field | observed |
| --- | --- |
| `c2_contract` | **PASS** `first_bad=ok` |
| `c2_guards` | **vtcm=0x3** (both bits), **l2=0x3** (both bits), untouched=1 |
| `c2_guard_echo` | **vtcm=0x5a5a5a5a l2=0x5a5a5a5a** expected=0x5a5a5a5a; `c2_guard_echo_match vtcm=1 l2=1` |
| `c2_failure` | 0, `NONE`; `c2_first_bad region=0 word=0x0000` |
| `c2_label` | **`C2_MINIMAL_SEQUENCE_SUPPORTED`** |
| `c2_observation` | deadic=0 c1=0 c2_nonzero=0 c2_zero=0 ambiguous=0 zero_loss=0 **match=1024** unknown=0 x_mismatch=0 |
| `c2_observed_sha256_p` | `8bf9e9616e904d3eff13e00361ec04eb37f966553313e525b9d5a7646c3e513c` |
| `c2_observed_sha256_x` | `3fcddb24e66920f21ff2818aea0f3003f344ac006b546047e3151e6bce1a3309` |
| `c2_expected_sha256_p` | `f0d5969d7e978e828f75f088aba27b17e8a1de77577ec2ff547dc91badb8ee7e` |
| `c2_expected_sha256_x` | `3fcddb24e66920f21ff2818aea0f3003f344ac006b546047e3151e6bce1a3309` |
| `c2_digest_match` | p=0, x=1 |
| `c2_cell260` | observed=`0x27d6` allowed=`0x27d5,0x27d6` **in_set=1** digest_value=0x27d5 |
| `c2_counts` | mxclracc=1 mma=1 convert=2 store=2 copy_loops=1 copy_vectors=16 bias_sets=2 readbacks=2 bias_loads=2 |
| `c2_rs` | `0x0001,0x1000`; `c2_bias_sets=0,1`; `c2_store_addresses=6144,6144` |
| `c2_weight_tail` | pre=0xa141c3c9 post=0xa141c3c9 fnv_act=0xc6231266 fnv_wgt=0x8b88609f |
| `c2_schema` | `0x0c2a5005` (expected 0x0c2a5005) |
| `c2_address_gate` | `0x0000001f` (expected 0x1f) |
| `c2_build_id` | dsp=0x0c2a6002 dsp2=0x0c2a6002 host_expected=0x0c2a6002 |
| `c2_cleanup` | 0; `c2_results_ok=1`; `c2_rpc_status=0`; `c2_capture=1` |

The echo result is the R4-1 `0x5A5A5A5A` branch: **the unchanged rev3 vmem
fill landed**. The same run then passed the final guard check (0x3/0x3) after
the registered scalar re-fill. This does not retroactively identify the
rev3 guard failure cause; that stays for Phase E interpretation.

## 3. Cell 260 and the per-cell classification

`c2_digest_match p=0` is expected and is not a gate. Against the exact-double
expectation, the observed P has 1,023/1,024 cells matching; the only different
cell is decoded **260 (s=8, o=4) = `0x27D6`**, registered in-set alternative
to `0x27D5`. With that allowed value counted as a positive-payload match:

- `match=1024`, `unknown=0`, `c2_zero=0`, `zero_loss=0`, `ambiguous=0`,
  `c2_nonzero=0`, `c1=0`, `deadic=0`, `x_mismatch=0`;
- X is 1,024/1,024 equal and X[260] is 0;
- §6 row 3 applies to all cells, no row 8 cell remains;
- therefore the §9 terminal class is **`C2_MINIMAL_SEQUENCE_SUPPORTED`**.

The observed P digest is identical to the rev3 observation
(`8bf9e961…e513c`), not the exact-double digest `f0d5969d…`. This is the
registered cell-260 allowed-set case, not a contract failure.

## 4. Critical interval and budget

- The single C2 body call executed the critical interval **once in this session
  (C2 cumulative: 2**, counting the rev3 critical-interval execution).
  Metadata: `mxclracc=1 mma=1 convert=2 store=2`, copy loop 1 / 16 vectors,
  Rs `0x0001` then `0x1000`, both stores 6144.
- **Budget consumed**: 1 build (Phase A), 1 gate acquisition, 1 device
  session, 1 identity call, 1 body run, 0 retries. That is the whole rev4
  ceiling. No second session and no retry.

## 5. Evidence files

Pre-run: `skel.bin`, `skel.sha256`, `host.sha256`, `stub.sha256`, `audit.txt`,
`disasm-handler.txt`, `disasm-build-operands.txt`, `disasm-pack-tile.txt`,
`nm.txt`, `README.md`, `PREVALIDATION.md`.

Run: `identity.txt`, `body-stdout.txt`, `body-slots.csv`, `body-meta.csv`,
`run_utc.txt`, `gate_status.txt`, `gate_audit_excerpt.txt`, `device_dir.txt`,
`session.txt`, `READINGS.md`.

The SHA-256 of the sanitized `session.txt` is
`9988463af510a4b7d8f39ba7b25f293a1d2a3ccba985dc741410d42a2de51d47`;
body outputs are verbatim (`cef7f968…` body-stdout.txt, `93394c34…`
body-slots.csv, `24a7c7ec…` body-meta.csv).

## 6. Labels

| label | after this run |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | unchanged |
| `C2` | **`C2_MINIMAL_SEQUENCE_SUPPORTED`** (§9 terminal; one run, not PROVEN) |
| D8 | `D8_NO_VIOLATION_OBSERVED` (unchanged) |

Phase E independent post-validation: **PASS, 22 checks, 0 fail** —
[POSTVALIDATION.md](POSTVALIDATION.md). The terminal class
`C2_MINIMAL_SEQUENCE_SUPPORTED` is confirmed.

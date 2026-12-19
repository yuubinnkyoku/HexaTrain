# N1 rev 2 Mode 48 run — run record and terminal class

Run: 2026-12-19. One gate acquisition, one session, one identity call, one
Mode 48 body run (q=6), zero retries. Binding registration:
[docs/hmx-v81-n1-acc-probe-device-prereg.md](../../hmx-v81-n1-acc-probe-device-prereg.md)
revision 2 (§16); Phase B PASS was recorded (worklog §87) before the run.

**Terminal class (prereg §8, first match): `N1_ACC_UNMODELED`.**
The contract PASSED; no registered model (M0–M3) matches all 14,336 slots;
3,329 of the mismatching slots are outside the pre-registered boundary
neighbourhood. **No numeric interpretation beyond the registered class;
no retry.**

## 1. Raw evidence (first)

```text
n1_contract=PASS first_bad=ok
n1_selector mode=48 q_echo=6 conditions=7
n1_schema=0x0c2a5007 expected=0x0c2a5007
n1_counts mxclracc=7 mma=7 convert=14 store=14 conditions=7 readbacks=14 bias_sets=2 bias_loads=2
n1_rs=0x0001,0x1000
n1_bias_sets=0,1
n1_store_addresses=6144,6144
n1_guards vtcm=0x3 l2=0x3 untouched=1
n1_guard_echo vtcm=0x5a5a5a5a l2=0x5a5a5a5a expected=0x5a5a5a5a
n1_guard_echo_match vtcm=1 l2=1
n1_failure=0 first_bad_word=0x00000000
n1_address_gate=0x0000001f expected=0x0000001f
n1_cleanup=0 results_ok=1
n1_build_id dsp=0x0c2a6004 dsp2=0x0c2a6004 host_expected=0x0c2a6004
n1_fnv_act=0xb750a99e expected=0xb750a99e
n1_fnv_wgt=0x4003881f expected=0x4003881f
n1_wtail pre=0xa7b537c5 post=0xa7b537c5 expected=0xa7b537c5
n1_observation model_mismatch_slots m0=6879 m1=6879 m2=6847 m3=6848
n1_observation model_mismatch_cells m0=6879 m1=6879 m2=6847 m3=6847
n1_boundary_mismatch_slots=3550 nonboundary_mismatch_slots=3329
n1_boundary_mismatch_cells=3550 nonboundary_mismatch_cells=3329
n1_matching_models=0 matched_model=-1
n1_label=N1_ACC_UNMODELED
```

Observed SHA-256 per condition (positive and negative halves are equal in
every condition):

| c | condition | observed SHA-256 (both halves) |
| ---: | --- | --- |
| 0 | B1_replay_c2_cell260 | `3fcddb24e66920f21ff2818aea0f3003f344ac006b546047e3151e6bce1a3309` |
| 1 | B2_boundary_sweep_0p03 | `e5a00aa9991ac8a5ee3109844d84a55583bd20572ad3ffcd42792f3c36b183ad` |
| 2 | B3_magnitude_sweep | `e5a00aa9991ac8a5ee3109844d84a55583bd20572ad3ffcd42792f3c36b183ad` |
| 3 | B4_rn16_ties | `e5a00aa9991ac8a5ee3109844d84a55583bd20572ad3ffcd42792f3c36b183ad` |
| 4 | B5_single_product | `00a69792fdb8108a33d6633b5e0edf7f1ba9e708502e54231fce562c17f0ae14` |
| 5 | B6_order_permutations | `36bd66eb72121325a9ec4db8aa9b7f64c417a66c23835939c853034ffb11bf94` |
| 6 | B7_cancellation | `ba9dbba82fb8dc8c2dca2d880bccac2b457c31e5fefe65dde92a243624e31610` |

## 2. Classification and per-cell comparison

Per-cell observed-vs-all-model table:
[observed-vs-model.csv](observed-vs-model.csv) (7,168 decoded cells ×
observed pos/neg, M0–M3 pos/neg, boundary mask). Per-condition mismatch
counts (slots of 2,048) are in [model-match-summary.csv](model-match-summary.csv):

| condition | M0 | M1 | M2 | M3 |
| --- | ---: | ---: | ---: | ---: |
| B1 | 1023 | 1023 | 1023 | 1024 |
| B2 | 1024 | 1024 | 1024 | 1024 |
| B3 | 1024 | 1024 | 1024 | 1024 |
| B4 | 992 | 992 | 992 | 992 |
| B5 | 1024 | 1024 | 1024 | 1024 |
| B6 | 1024 | 1024 | 1024 | 1024 |
| B7 | 768 | 768 | 736 | 736 |
| **total / 14336** | **6879** | **6879** | **6847** | **6848** |

The §8 branches:

- all slots = M0? **No** (6,879 mismatch slots).
- exactly one model matches all? **No** (`n1_matching_models=0`).
- all mismatches boundary-neighbourhood only? **No** — 3,550 boundary and
  **3,329 non-boundary** mismatching slots (per-condition boundary counts:
  423, 576, 640, 992, 0, 535, 384).
- therefore **`N1_ACC_UNMODELED`**.

Registration-defined consequence: the simple accumulator models do not
explain this battery; a full-tile registration must be postponed and
re-registered. No model may be added after the run.

**Raw structural observation for re-analysis (not a new classification):**
for all seven conditions, **both** the positive and negative result halves
are exactly equal to each other and to the M0 exact-double **negative-branch**
array (`M0[cond][neg]`): 14,336 of 14,336 slots match that array. Thus the
positive half did not carry the expected positive payload. This is a
descriptive fact from the raw slots; root cause is not asserted here and
is left to Phase E / a new registration.

## 3. Session, gate, critical execution and budget

| item | value |
| --- | --- |
| runner preflight | **PASS** before gate; checked line 183 `... ./hexatrain_hmx_acc_residual_test 6 48"`; old C2 argument absent (`session.txt` lines 1–4) |
| gate | ACQUIRE 22:51:30 JST → RELEASE 22:51:51 JST, pid 9459; wrapper exit 0, runner exit 0 |
| identity | `online_endpoints=2`, serialno `324753221196`; `build_id=0x0c2a6004`; IDENTITY_OK=PASS; deploy 3 digests equal |
| mem | `mem_available_kb=7574092` → `N1_BODY_MEM_OK` |
| gate snapshot | `lock: HELD project=hexatrain-n1-acc-probe pid=9459 since=2026-12-19 22:51:29`; `token: hexatrain-n1-acc-probe pid=9459 at=2026-12-19 22:51:29`; `mem: MemAvailable=7 GB (7581968 kB)` |
| run clock | start `2026-12-19T13:51:31Z`, end `2026-12-19T13:51:50Z`, `stop_status=0` |
| conditions executed | **7 of 7** (B1–B7), `mxclracc=7 mma=7 convert=14 store=14`, readbacks 14, bias_sets 2, bias_loads 2 |
| budget consumed | **1 build / 1 gate / 1 session / 1 identity / 1 body invocation / 0 retry** — rev2 ceiling fully consumed |

The preflight line was recorded before `[gate] MemAvailable=7GB >= 1GB OK`
in the same session log. Every condition produced 2,048 result slots; total
14,336 slots and 32 metadata words captured (`body-slots.csv`,
`body-meta.csv`), with no `c2_*` lines in the body stdout.

## 4. Evidence files

Run: `session.txt` (endpoint/worktree redacted),
`body-stdout.txt` (44,444 B), `body-slots.csv` (14,336 fields),
`body-meta.csv` (32 fields), `identity.txt`, `run_utc.txt`,
`gate_status.txt`, `gate_audit_excerpt.txt`, `device_dir.txt`,
`observed-vs-model.csv`, `model-match-summary.csv`, this READINGS.md.
Pre-run: `skel.bin` (67,800 B), hashes, `audit.txt`, `disasm-handler.txt`,
`nm.txt`, `README.md`, `PREVALIDATION.md`, `expected-digests.csv`,
`battery-design.csv`, `preflight-pass.txt`, `preflight-bad.txt`.

SHA-256 of run files: `body-stdout.txt` `579edac8…b8bbb`;
`body-slots.csv` `adf12f48…b934c`; `body-meta.csv` `a16acc8e…ca851`;
redacted `session.txt` `c110a9b1…50268`; `gate_status.txt`
`292c58db…211e0`; `gate_audit_excerpt.txt` `28110ad5…2f31`.

## 5. Labels

| label | value |
| --- | --- |
| N1 rev2 | **`N1_ACC_UNMODELED`** |
| N1 rev1 | `N1_CONTRACT_FAILED` (unchanged, historical) |
| `B3_R2_SYNC_UNPROVEN` | unchanged |
| C2 | `C2_MINIMAL_SEQUENCE_SUPPORTED` (unchanged) |
| D8 | `D8_NO_VIOLATION_OBSERVED` (unchanged) |

Phase E independent post-validation: **PASS** — see
[POSTVALIDATION.md](POSTVALIDATION.md). The class
`N1_ACC_UNMODELED` is confirmed.

## 6. Post-run offline disassembly audit addendum

The later zero-device static audit identified the implementation cause of
the duplicated negative half: **the N1 rev2 bias1 pointer omitted the
low-bit bias-set select (`bias1_reg` lacked `| 1u`, unlike C2 rev4), so both
bias loads went to set 0**. The positive-half store/readback path was found
correct. See [OFFLINE_DISASM_AUDIT.md](OFFLINE_DISASM_AUDIT.md). This does
not change the registered terminal class.

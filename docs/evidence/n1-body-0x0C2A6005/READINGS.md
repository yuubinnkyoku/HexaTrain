# N1 rev 3 Mode 48 run — run record and terminal class

Run: 2026-12-20. One gate acquisition, one session, one identity call, one
Mode 48 body run (q=6), zero retries. Binding registration:
[docs/hmx-v81-n1-acc-probe-device-prereg.md](../../hmx-v81-n1-acc-probe-device-prereg.md)
revision 3 (§17); Phase B PASS was recorded (worklog §92) before the run.

**Terminal class (prereg §8, first match):
`N1_ACC_BOUNDARY_DEVIATION_UNMODELED`.**
The contract PASSED; at least one slot differs from M0, **all differing
slots are in the pre-registered boundary neighbourhood** (28 boundary / 0
non-boundary), and no single model matches all slots. **No further numeric
interpretation; no retry.**

## 1. Raw evidence (first)

```text
n1_contract=PASS first_bad=ok
n1_selector mode=48 q_echo=6 conditions=7
n1_schema=0x0c2a5008 expected=0x0c2a5008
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
n1_build_id dsp=0x0c2a6005 dsp2=0x0c2a6005 host_expected=0x0c2a6005
n1_fnv_act=0xb750a99e expected=0xb750a99e
n1_fnv_wgt=0x4003881f expected=0x4003881f
n1_wtail pre=0xa7b537c5 post=0xa7b537c5 expected=0xa7b537c5
n1_observation model_mismatch_slots m0=28 m1=28 m2=57 m3=61
n1_observation model_mismatch_cells m0=28 m1=28 m2=57 m3=61
n1_boundary_mismatch_slots=28 nonboundary_mismatch_slots=0
n1_boundary_mismatch_cells=28 nonboundary_mismatch_cells=0
n1_matching_models=0 matched_model=-1
n1_label=N1_ACC_BOUNDARY_DEVIATION_UNMODELED
```

Observed SHA-256 per condition (positive / negative):

| c | condition | observed pos | observed neg |
| ---: | --- | --- | --- |
| 0 | B1_replay_c2_cell260 | `8bf9e9616e904d3eff13e00361ec04eb37f966553313e525b9d5a7646c3e513c` | `3fcddb24e66920f21ff2818aea0f3003f344ac006b546047e3151e6bce1a3309` |
| 1 | B2_boundary_sweep_0p03 | `348916243aab334e7c0071940ddda9120d89fc20ad03d1f15233f80c45493688` | `e5a00aa9991ac8a5ee3109844d84a55583bd20572ad3ffcd42792f3c36b183ad` |
| 2 | B3_magnitude_sweep | `4686ce59835e7dbe23d1247393e331a8021609c7014a07ff4d873dc9c266bfda` | `e5a00aa9991ac8a5ee3109844d84a55583bd20572ad3ffcd42792f3c36b183ad` |
| 3 | B4_rn16_ties | `cc16d2d1487e23af2fa381fd2c14b3025e739aabaaee953aec16e4310db41fea` | `e5a00aa9991ac8a5ee3109844d84a55583bd20572ad3ffcd42792f3c36b183ad` |
| 4 | B5_single_product | `93f882f65e8b90590955793228832cb113a3293cb6c2e8969f316414133afa20` | `00a69792fdb8108a33d6633b5e0edf7f1ba9e708502e54231fce562c17f0ae14` |
| 5 | B6_order_permutations | `f790ae89737395bd9cd4fa47eef305688dd53a2975018cab9832c2a740e849f6` | `36bd66eb72121325a9ec4db8aa9b7f64c417a66c23835939c853034ffb11bf94` |
| 6 | B7_cancellation | `e8a35a40ee290fdad88964f392b66e1cc82bececc4a2cfe3ff8bc1fe2e6280bf` | `ba9dbba82fb8dc8c2dca2d880bccac2b457c31e5fefe65dde92a243624e31610` |

The B1 positive digest `8bf9e961…` is the C2 rev4 observed P digest; B1
cell260 is **`0x27D6`** (the C2 observation). The negative half agrees with
M0 in all 7 conditions (7,168/7,168 slots).

## 2. Classification and per-cell comparison

Full per-cell table: [observed-vs-model.csv](observed-vs-model.csv)
(7,168 decoded cells × observed pos/neg, M0–M3 pos/neg, boundary mask and
delta). Per-condition mismatch-slot counts (out of 2,048) from
[model-match-summary.csv](model-match-summary.csv):

| condition | M0 | M1 | M2 | M3 |
| --- | ---: | ---: | ---: | ---: |
| B1 | 1 | 1 | 1 | 1 |
| B2 | 0 | 0 | 0 | 0 |
| B3 | 0 | 0 | 0 | 0 |
| B4 | 0 | 0 | 0 | 0 |
| B5 | 0 | 0 | 0 | 0 |
| B6 | 27 | 27 | 24 | 28 |
| B7 | 0 | 0 | 32 | 32 |
| **total / 14336** | **28** | **28** | **57** | **61** |

§8 branches:

- all slots = M0? **No** (28 mismatches; M1 equals M0 on fp16 products).
- exactly one model matches all? **No** (`n1_matching_models=0`).
- all M0 mismatches boundary-neighbourhood only? **Yes** — 28 boundary,
  **0 non-boundary** — so this is the first matching branch.
- → **`N1_ACC_BOUNDARY_DEVIATION_UNMODELED`**.

All 28 deviations are in the **positive half**; the negative half is
completely unmodified. Every deviant is +1 ULP relative to M0
(`0x27D5 → 0x27D6`); there are no negative-direction deviations. The
complete deviation list is [boundary-deviation-summary.csv](boundary-deviation-summary.csv)
(28 rows, with boundary distance).

## 3. Measured boundary location, direction and magnitude

- Only two conditions deviate from M0: **B1 cell 260** (s=8, o=4) and
  **B6 at 27 of the 32 diagonal cells** (s=o=0,2,3,4,6,7,8,9,10,12,13,14,16,
  17,18,19,20,21,22,23,25,26,27,28,29,30,31). The 5 diagonal permutations
  s∈{1,5,11,15,24} stay at M0.
- All 28 exact scaled values are the same: `64*acc0 =
  0.030598640441894531`, **0.1875 ULP below** the `0x27D5/0x27D6` RN16
  midpoint (local ULP = `1.52587890625e-05`, FP16 values
  `0.0305938720703125 → 0.030609130859375`). Direction: **up** by exactly
  **1 ULP**.
- **No simple boundary-distance threshold was observed.** B2's full
  1/16-ULP sweep (all 1,024 cells) matches M0, including its 576
  boundary-mask cells; B3, B4 and B7 also match M0. B2, B3 and B7 each
  contain boundary-mask cells at the same d=0.1875 ULP (4, 8 and 8 columns
  respectively, all 32-row repeated) that still match M0. At the same exact
  value and d=0.1875, 27 of the 32 B6 permutations (plus B1) round up while
  the other five stay at M0: the flip is order-dependent, not a simple
  function of distance.

Thus the registered boundary-only branch is the correct classification:
deviation is confined to boundary-neighbourhood cells, but the boundary
distance and the registered accumulator models do not predict which cells
flip.

## 4. Session, gate, critical execution and budget

| item | value |
| --- | --- |
| runner preflight | **PASS** before gate; L183 exact `... ./hexatrain_hmx_acc_residual_test 6 48"`; old C2 argument absent (`session.txt` lines 1–4) |
| gate | ACQUIRE 09:15:24 JST → RELEASE 09:16:17 JST, pid 547; wrapper exit 0, runner exit 0 |
| identity | `online_endpoints=2`, serialno `324753221196`; build_id `0x0c2a6005`; IDENTITY_OK=PASS; deploy 3 digests equal |
| mem | `mem_available_kb=7181628` → `N1_BODY_MEM_OK`; gate snapshot `MemAvailable=6 GB (7152384 kB)` |
| gate snapshot | `lock: HELD project=hexatrain-n1-acc-probe pid=547 since=2026-12-20 09:15:23`; `token: ... pid=547 at=2026-12-20 09:15:23` |
| run clock | start `2026-12-20T00:15:27Z`, end `2026-12-20T00:16:10Z`, `stop_status=0` |
| conditions executed | **7 of 7** (B1–B7), `mxclracc=7 mma=7 convert=14 store=14`, readbacks 14, bias_sets 2, bias_loads 2 |
| budget consumed | **1 build / 1 gate / 1 session / 1 identity / 1 body invocation / 0 retry** — rev3 ceiling fully consumed |

The preflight line was recorded before `[gate] MemAvailable=6GB >= 1GB OK`
in the same session log. 14,336 result slots and 32 metadata words
captured (`body-slots.csv`, `body-meta.csv`); no `c2_*` lines. `n1_lines=35`.

## 5. Evidence files

Run: `session.txt` (endpoint/worktree redacted),
`body-stdout.txt` (55,639 B), `body-slots.csv` (14,336 fields),
`body-meta.csv` (32 fields), `identity.txt`, `run_utc.txt`,
`gate_status.txt`, `gate_audit_excerpt.txt`, `device_dir.txt`,
`observed-vs-model.csv`, `model-match-summary.csv`,
`boundary-deviation-summary.csv`, this READINGS.md.
Pre-run: `skel.bin` (67,800 B), hashes, `audit.txt`,
`audit-rev2-negative.txt`, `disasm-handler.txt`, `nm.txt`, `README.md`,
`PREVALIDATION.md`, `expected-digests.csv`, `battery-design.csv`,
`preflight-pass.txt`, `preflight-bad.txt`.

SHA-256 of run files: `body-stdout.txt` `be07c90b…f5aaf8`;
`body-slots.csv` `801e7f72…f67969b9`; `body-meta.csv` `8a220836…f08fc90`;
redacted `session.txt` `2aac46aa…f88654f`; `gate_status.txt`
`7db6dc5c…20e8a6`; `gate_audit_excerpt.txt` `45103710…eb4e34`.

## 6. Labels

| label | value |
| --- | --- |
| N1 rev3 | **`N1_ACC_BOUNDARY_DEVIATION_UNMODELED`** |
| N1 rev2 | `N1_ACC_UNMODELED` (unchanged, historical) |
| N1 rev1 | `N1_CONTRACT_FAILED` (unchanged, historical) |
| `B3_R2_SYNC_UNPROVEN` | unchanged |
| C2 | `C2_MINIMAL_SEQUENCE_SUPPORTED` (unchanged) |
| D8 | `D8_NO_VIOLATION_OBSERVED` (unchanged) |

Phase E independent post-validation: **PASS** — see
[POSTVALIDATION.md](POSTVALIDATION.md). The class
`N1_ACC_BOUNDARY_DEVIATION_UNMODELED` is confirmed.

# N1 HMX accumulator probe — evidence contract (revision 1)

Companion to [hmx-v81-n1-acc-probe-device-prereg.md](hmx-v81-n1-acc-probe-device-prereg.md).
Status: **AUDIT RECORD, CPU-only**; no device has been touched for this
registration. Mode 48, q=6, schema `0x0C2A5006`, stamp `0x0C2A6003`.

**Revision 2 supersession note:** the operative rev2 values are schema
`0x0C2A5007`, stamp `0x0C2A6004`, evidence directory
`docs/evidence/n1-body-0x0C2A6004/`, and branch
`codex/hmx-n1-rev2-20261219`. All scientific fields and the expected-digest
contents are unchanged from rev1. See §8.

**Revision 3 supersession note:** operative rev3 values are schema
`0x0C2A5008`, stamp `0x0C2A6005`, evidence directory
`docs/evidence/n1-body-0x0C2A6005/`, branch
`codex/hmx-n1-rev3-20261220`; the scientific fields are unchanged. See §9.

## 1. Where the registered values live

- `host_tests/hmx_acc_residual_rpc/hmx_n1_cases.h` — frozen A/W inputs for
  seven conditions (decoded layout `A[s*32+i]`, `W[o*32+i]`).
- `host_tests/hmx_acc_residual_rpc/hmx_n1_expected.h` — the four model
  expectation arrays (`[4][7][2][1024]`), the boundary mask
  (`[7][1024]`), 56 per-array digests, model/condition names.
- `docs/evidence/n1-body-0x0C2A6003/expected-digests.csv` — 56 rows
  (`condition,model,half,sha256`) in the canonical serialisation.
- `docs/evidence/n1-body-0x0C2A6003/battery-design.csv` — the condition list
  and boundary-mask counts.
- `scripts/gen_hmx_n1_battery.py` — deterministic pre-run generator.
  `hmx_n1_independent_test.py` independently recomputes and audits all of
  these.

All digests are SHA-256 over u16 little-endian decoded cell order for one
1024-value sign half (positive or negative). The digest is a report key and
not the classifier gate. The prereg's "combined" digest is
`SHA-256( raw-SHA-256(pos half) || raw-SHA-256(neg half) )`.

## 2. Result layout (exact)

`HMX_N1_CONDITIONS=7`, `HMX_N1_CELLS=1024`, `HMX_N1_SLOTS_PER_COND=2048`,
`HMX_N1_RESULT_SLOTS=14336`. For condition c in the B1..B7 order:

```
slots[c*2048 + 0..1023]    = Convert #1 (Rs=0x0001, shape0) stored value,
                             decoded cell order s*32+o
slots[c*2048 + 1024..2047] = Convert #2 (Rs=0x1000, shape4) stored value,
                             decoded cell order, with negative clamp
```

The host reads these 32-bit slots exactly and compares `(slot & 0xFFFF)` to
`hmx_n1_expected[model][c][half][i]`. Every slot must be 0..0xFFFF; result
length exactly 14336.

## 3. Condition meanings

| index | name | the probe |
| ---: | --- | --- |
| 0 | B1_replay_c2_cell260 | C2 rev4 full plain fixture; cell260 has M0/M1 0x27D5, M2 0x27D4, M3 0x27D6 |
| 1 | B2_boundary_sweep_0p03 | 32-point e=k/16 ULP sweep across the 0x27D5/0x27D6 midpoint, all A=2^-10 |
| 2 | B3_magnitude_sweep | 4 bands (subnormal boundary 0x03FF, small 0x1000, ~1 0x3C00, ~64 0x5400) × 8 offsets |
| 3 | B4_rn16_ties | 32 exact midpoint ties, even and odd lower values |
| 4 | B5_single_product | one product per cell at i=0 |
| 5 | B6_order_permutations | 32 diagonal same-multiset permutations; off-diagonal auxiliary |
| 6 | B7_cancellation | mixed-sign ±1 cancellation around the zero/subnormal boundary |

## 4. Classification (pre-registered order)

1. `N1_CONTRACT_FAILED` — any contract gate failure; no numeric interpretation.
2. `N1_ACC_EXACT_CONFIRMED` — all 14,336 slots equal M0.
3. `N1_ACC_MODEL_IDENTIFIED` — exactly one model M0–M3 equals all 14,336
   slots.
4. `N1_ACC_BOUNDARY_DEVIATION_UNMODELED` — at least one slot differs from
   M0, every differing slot has the boundary mask set, and no single model
   matches all.
5. `N1_ACC_UNMODELED` — otherwise.

M0 is the exact-double sequential sum. M1 is f32-rounded products then a
binary64 sequential sum; for fp16×fp16 it equals M0 exactly. M2 is the C2
f32 chain. M3 is an adjacent-pair f32 balanced tree over exact products.
The full formulas are prereg §4. There is no post-run model.

**Boundary mask**: for the exact M0 unrounded accumulator value
`x=64*abs(acc0)`, let a<b be adjacent fp16 grid values bracketing x and
u=b-a. Cell is boundary-neighbourhood iff
`abs(x-(a+b)/2)/u <= 0.25`. Ties give 0. The mask is computed from frozen
M0 only and stored in `hmx_n1_boundary_mask`. Pre-run counts:
`[423, 576, 640, 1024, 0, 535, 512]`.

## 5. Host contract gate (Mode 48)

`hmx_n1_contract_check(meta,32,q,expected_build_id)` checks the metadata
below; `hmx_n1_results_ok(slots,14336)` checks length and range.
`contract_ok = all_ok && results_ok && rpc_status==0 && captured &&
close_status==0`. The echo words are **not** a gate.

### 5.1 Shared words 0..8

| word | meaning | required |
| ---: | --- | --- |
| 0 | magic | `0x484D5831` |
| 1 | arch | 81 |
| 2 | VTCM bytes | 12288 |
| 3 | elapsed (run() owned) | ignored by contract |
| 4 | power status | 0 |
| 5 | lock A | 0 |
| 6 | lock B | 0 |
| 7 | HMX executed | 1 |
| 8 | trials | 1 |

### 5.2 N1 metadata words 9..31

| word | field | required / meaning |
| ---: | --- | --- |
| 9 | BUILD_ID | `0x0C2A6003` |
| 10 | SELECTOR | mode 48 (`0x30`) at low byte, q=6 at next byte → `0x0630` |
| 11 | COUNTS_A | `mxclracc=7, mma=7, convert=14, store=14` packed by bytes: `7 + 7<<8 + 14<<16 + 14<<24` |
| 12 | COUNTS_B | low byte conditions=7, next byte readbacks=14, next byte bias_sets=2, high=0 |
| 13 | RS_PAIR | `0x0001,0x1000` (two 16-bit halves) |
| 14 | BIAS_PAIR | bias set 0 then 1 (`0 | 1<<8`) |
| 15 | STORE_ADDR_PAIR | both 6144 (`6144 | 6144<<16`) |
| 16 | VTCM_GUARD | 0x3 = both guard regions intact |
| 17 | L2_GUARD | 0x3 = both L2 guard regions intact |
| 18 | UNTOUCHED | 1 = all 5,376 untouched bytes 0x00 |
| 19 | WTAIL_PRE | final loaded condition (B7) W tail-128 FNV: `0xA7B537C5` |
| 20 | WTAIL_POST | equal to w19 |
| 21 | FAILURE | 0 = `N1_FAIL_NONE` |
| 22 | FIRST_BAD | 0 = none |
| 23 | SCHEMA | `0x0C2A5006` |
| 24 | BUILD_ID2 | `0x0C2A6003` |
| 25 | BIAS_LOADS | 2 |
| 26 | ADDRESS_GATE | 0x1F |
| 27 | FNV_ACT | aggregate FNV1a32 of all seven packed A tiles: `0xB750A99E` |
| 28 | FNV_WGT | aggregate FNV1a32 of all seven packed W tiles: `0x4003881F` |
| 29 | GUARD_ECHO_VTCM | expected `0x5A5A5A5A`; **diagnostic non-gate**; `guard_lo[0] | guard_hi[0]<<16` |
| 30 | CLEANUP | 0 |
| 31 | GUARD_ECHO_L2 | expected `0x5A5A5A5A`; **diagnostic non-gate**; `p_guard_lo[0] | p_guard_hi[0]<<16` |

`w29` and `w31` are set after the rev3 vmem guard fills and `syncht`; then
the 4×32 `memw` scalar guard refill runs and `syncht` is issued. Their echo
value is for READINGS only and must never make a contract gate pass/fail.
`w16/w17` describe guards after all 7 conditions.

Failure codes: 0 none, 1 guard, 2 untouched, 3 FNV, 4 address, 5 HVX lock.
The first_bad word packs the failing guard word in bits 0..15 and region
code in bits 16..23 (C2 rev4 region codes: 1 VTCM low, 2 VTCM high, 3 L2
low, 4 L2 high, 5 untouched).

## 6. Disassembly audit

`scripts/audit_hmx_n1_disasm.py` (run through the .ps1 wrapper) checks the
actual V81 object `build/d8skel/n1-body.so`, symbol `run_mode48_n1_batch`:
one static mxclracc/MMA/two-convert/two-store template executed in a loop
with counter #7; count increments to 7; per-condition operations are inside
the loop; store pointer is base+0x1800; store RT 0x700; operand RT 0x77c /
0x7ff; Rs 0x0001 then 0x1000; guard echo 4 scalar reads + 2 metadata writes
and four 32-iteration memw guard refill loops before the condition loop;
two bias loads before the loop. Static counts ×7 = dynamic counts 7/7/14/14.
The audit output is stored as `audit.txt`.

## 7. Reproduction and known checks

- `python scripts/gen_hmx_n1_battery.py` — regenerate all generated headers
  and CSVs from the frozen C2 operand dump (B1 only uses that dump).
- `python host_tests/hmx_acc_residual_rpc/hmx_n1_independent_test.py`
  — **164 checks, 0 fail** after the final header; verifies all 56 digests,
  M1=M0, B6 diagonal multiset, B5 single-product structure, boundary mask,
  FNV constants and the B1 C2 anchors.
- `scripts/run_hmx_n1_cpu.ps1` → `n1_cpu=PASS`: the above plus the C host
  selftest **35 checks, 0 fail**.
- `scripts/audit_hmx_n1_disasm.ps1` → **35 checks, 0 fail**.
- `verify.ps1 -Profile Fast` runs the C2 rev4 gate and the new N1 gate.

No device output is referenced by any expected value here. No C2 value or
evidence file was changed for N1.

## 8. Revision 2 supersession (2026-12-19)

Revision 1 is closed with `N1_CONTRACT_FAILED` (wrong-mode invocation; no
N1 condition ran). Rev2 is a new registration of the same battery after
Phase B PASS; it is not a retry. The operative changes are:

- schema `0x0C2A5007` (metadata w23) and stamp `0x0C2A6004` (metadata
  w9/w24 and `-DHMX_PROBE_BUILD_ID`);
- branch `codex/hmx-n1-rev2-20261219` and evidence directory
  `docs/evidence/n1-body-0x0C2A6004/` (rev1 evidence preserved);
- the runner pre-gate argument self-check described in prereg §16.2:
  exact `./hexatrain_hmx_acc_residual_test 6 48` line, old C2 mode argument
  absent; FAIL exits 90 before `gate.sh`, PASS execs the gate and re-runs
  the script with `N1_BODY_INSIDE_GATE=1`.

The 32-word layout in §5.2 is unchanged except w9/w24 = `0x0C2A6004` and
w23 = `0x0C2A5007`; w29/w31 remain non-gate `0x5A5A5A5A` echoes. The
scientific contract (cases, expectations, 56 digests, boundary mask, FNV,
classification) is bit-identical to rev1. The host test constants and the
disasm audit were updated only for the new schema/stamp. `scripts/run_n1_body.sh`
now self-gates after its preflight; do not wrap it in another gate call.

## 9. Revision 3 supersession (2026-12-20)

Revision 3 repeats the same scientific contract after the rev2 offline
audit (`b5a890f`) proved the rev2 `bias1_reg` omitted the low-bit bias-set
index. For rev3:

- metadata w9/w24 = `0x0C2A6005`, w23 = `0x0C2A5008`; all other word
  requirements, results layout, guards, FNV constants and classifier are
  unchanged from rev1/rev2;
- the only scientific code change is
  `bias1_reg = ((uintptr_t)bias1) | 1u;` in `hmx_mode48_n1.h`, restoring
  the C2 rev4 bias-set index pattern;
- the disasm audit additionally checks distinct bias pointer registers and
  `bias1_set_index_setbit_0`. Positive control: rev3 37 checks PASS.
  Negative control on the rev2 object: FAIL including
  `FAIL bias1_set_index_setbit_0` (`audit-rev2-negative.txt`);
- c2 revision index values are updated only where the rev3 build constants
  require; expected headers and digest CSVs are byte-identical to rev2.

The runner pre-gate `6 48` self-check (previously `preflight-pass.txt` /
`preflight-bad.txt`) was re-tested for rev3. The rev3 evidence directory has
the new `skel.bin`, host/stub hashes, audit output, both preflight logs and
the positive/negative audit controls.
